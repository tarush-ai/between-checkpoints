"""Adapt pinned production Taps and Trainer in an isolated operator process."""
from contextlib import contextmanager
from .control import require_tap
from .restore import advance, after, batch_at, bits, cuda, parameters, require
from .routes import INTACT, compare_oracle, evidence, gold, installed


@contextmanager
def loss_source(loss, source, predictor):
    """Mask the cotangent of fused CE, never the denominator or the forward loss."""
    import torch
    if source is None:
        yield
        return
    cuda(source)
    require(source.shape == predictor.shape and source.dtype == torch.bool
            and not (source & ~predictor).any(), "invalid loss source")
    closure = dict(zip(loss.__code__.co_freevars, loss.__closure__ or ()))
    cell = closure["cross_entropy_loss"]
    original, offset = cell.cell_contents, 0

    def wrapped(*args, **kwargs):
        nonlocal offset
        result = original(*args, **kwargs)
        ce = result[0]
        mask = source[offset:offset + 48, :-1].reshape_as(ce)
        ce.register_hook(lambda g: g.masked_fill(~mask, 0))
        offset += 48
        return result

    cell.cell_contents = wrapped
    try:
        yield
        require(offset == 96, "CE source coverage")
    finally:
        cell.cell_contents = original


class _Sink:
    def take(self, *args):
        pass


def _energy(values):
    import torch
    return torch.stack([v.double().square().sum() for v in values]).sum().sqrt()


def _audit(world, session, investigation, contexts, k, selection):
    import torch
    packets = []
    for mu, ctx in enumerate(contexts):
        obs = evidence(ctx)
        indices = world.runtime.sites(k, selection.block, selection.unit, mu)
        fixture = gold(ctx, indices)
        idx = tuple(indices.T.unbind())
        fixture.update(native_u=obs["u"][idx], signed=obs["signed"][idx],
                       use=obs["mask"][idx], a=obs["a"][idx], c=obs["c"][idx],
                       isolated_u=None if obs["actual_u"] is None else obs["actual_u"][idx])
        check = world.call("capture.check", dict(kind="independent_local_vjp", update=k,
                           address=[selection.block, selection.unit], half=mu, fixture=fixture))
        compare_oracle(fixture["autodiff"], check["analytic"])
        require(check["independent"] is True and check["autodiff"] is True
                and check["native_envelope"] is True and check["receipt"],
                "independent analytical or native derivative parity")
        if obs["actual_u"] is not None:
            require(not obs["actual_u"][~obs["mask"]].any(), "route leaked past mask")
        # Retain exact sampled vectors, plus dense scalar energies on the designated uses.
        # Do not ship two full residual-width arrays for every update.
        u2 = obs["u"].square().sum(-1)
        if obs["actual_u"] is not None:
            u2 = torch.where(obs["mask"], obs["actual_u"].double().square().sum(-1), u2)
        world.stage("vjp", dict(update=k, arm=investigation, half=mu, gold=fixture,
                                review=check["receipt"], flags=obs["flags"], units=obs["units"],
                                surrogate=obs["surrogate"], isolated=obs["actual_u"] is not None))
        packets.append({name: obs[name] for name in ("a", "c", "s", "b", "signed", "rms", "mask")}
                       | {"u2": u2, "local": obs["local"]})
    require(len(packets) == 2, "microbatch count")
    return packets


def measured(world, session, k, *, arm="clean_duplicate", reference=False,
             flags=INTACT, selector=None, dose="1", force=False, source=None,
             coefficient=None, carry=False, projection=None, replacement=None, split=None,
             before_step=None, retain=False, expected_forward=None, use_override=None,
             gradient_delta=None, retain_message=False):
    """One actual optimizer step with a finite hook lifetime and pre-mutation evidence."""
    import torch
    world.fence()
    tr = session.trainer
    batch, mask = batch_at(session, world.pin, k)
    sel = world.selection(k, selector)
    require(sel.mask.shape == mask.shape, "use geometry")
    if use_override is not None:
        from dataclasses import replace
        require(not (use_override & ~sel.mask).any(), "unapproved use")
        sel = replace(sel, mask=use_override)
    if reference:
        require(flags == INTACT and source is coefficient is projection is replacement is None
                and not carry and not before_step and not split and gradient_delta is None,
                "edited reference")
    params = parameters(tr)
    block = tr.model.transformer.blocks[sel.block]
    tap = session.Taps(tr, mask, _Sink(), lambda stage: None)
    original_step, loss = tr.optim.step, tr.loss_fn
    info = dict(arm=arm, update=k, selector=selector or world.request["treatment"]["selector"],
                route=list(flags), dose=dose, attempt=session.attempt, carry=carry)
    retained = {}

    def step(*args, **kwargs):
        with torch.no_grad():
            require(len(tap.q) == len(params) and all(bits(a, g * tap.c)
                    for a, g in zip(tap.q, tap.g)), "unexpected clipping or absent gradient")
            ref = session.observation(k, sel.block, sel.unit) if reference else None
            if reference:
                require(ref is not None, "missing archival tap")
            obs = require_tap(tap, ref, sel, mask)
            if expected_forward is not None:
                require(bits(obs["CE"], expected_forward["CE"]) and
                        session.forward_id() == expected_forward["forward"],
                        "first intact-forward parity")
            applied = tap.c if coefficient is None else coefficient
            cuda(applied)
            require(applied.numel() == 1 and 0 <= applied <= 1, "clipping coefficient")
            for p, g in zip(params.values(), tap.g):
                require(p.grad is not None, "missing gradient is not zero")
                if carry:
                    p.grad.zero_()
                elif coefficient is not None:
                    p.grad.copy_(g * applied)
            info.update(obs, packets=_audit(world, session, arm, contexts, k, sel),
                        forward=session.forward_id(), native_clip=tap.c, applied_clip=applied,
                        raw_norm=tap.norm, scaled_norm=_energy(p.grad for p in params.values()),
                        learning_rate=tap.eta, denominator=196608,
                        micro_norms=(_energy(tap.g1), _energy(
                            g.double() - g1.double() for g, g1 in zip(tap.g, tap.g1))))
            if retain:
                retained["raw"] = dict(zip(params, tap.g))
                retained["gradient"] = {n: p.grad.detach().clone() for n, p in params.items()}
                retained["before"] = dict(zip(params, tap.theta))
            if retain_message:
                require(force, "isolated routed derivative required")
                retained["message"] = torch.cat([ctx["sent"] for ctx in contexts])
            if before_step:
                before_step(tr, params, info, dict(zip(params, tap.g)))
        return original_step(*args, **kwargs)

    # Taps snapshots the actual post-clip gradient before entering our inner step.
    try:
        with loss_source(loss, source, mask):
            tap.patch(tr.optim, "step", step)
            try:
                tap.arm()
                if gradient_delta is not None:
                    native_clip = tr.optim.clip_grads_and_collect_metrics
                    def adjusted(*args, **kwargs):
                        require(list(gradient_delta) == list(params), "delta order")
                        with torch.no_grad():
                            for name, p in params.items():
                                cuda(gradient_delta[name])
                                require(gradient_delta[name].shape == p.shape, "delta shape")
                                p.grad.add_(gradient_delta[name])
                        return native_clip(*args, **kwargs)
                    tap.patch(tr.optim, "clip_grads_and_collect_metrics", adjusted)
                with installed(block, sel, flags, dose, force=force, projection=projection,
                               replacement=replacement, split=split) as contexts:
                    train_loss = advance(tr, batch)
            finally:
                tap.close()
    finally:
        for ctx in locals().get("contexts", ()):
            ctx.clear()
    after(session, world.pin, k, train_loss, reference=reference)
    with torch.no_grad():
        deltas, align = [], []
        for p, old, g, prior in zip(params.values(), tap.theta, tap.g, tap.old):
            require((tr.optim.state[p]["step"].to(p.device) == prior + 1).all(),
                    "skipped optimizer state")
            delta = p.double() - old.double()
            deltas.append(delta.square().sum())
            align.append((delta * g.double()).sum())
        info.update(train_loss=train_loss, step_by_parameter=torch.stack(deltas).sqrt(),
                    gradient_dot_step=torch.stack(align), step_norm=torch.stack(deltas).sum().sqrt(),
                    state=session.state_id())
        require(torch.isfinite(info["step_norm"]), "nonfinite update")
    world.stage("update", info)
    return info | retained

