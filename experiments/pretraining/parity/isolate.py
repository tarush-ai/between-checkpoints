"""Experiment B. Freeze actual first microbatch primals and incoming gradients."""

import torch
from flash_attn import flash_attn_func


def bits(t):
    return t.detach().contiguous().reshape(-1).view(torch.uint8)


def probe(name, fn, emit, n=100):
    ref = None
    for i in range(n):
        out = fn()
        if ref is None:
            ref = [x.detach().clone() for x in out]
            bad = [0] * len(ref)
            first = [None] * len(ref)
            print(name, [tuple(x.shape) for x in out[:4]], flush=True)
        else:
            for j, (x, y) in enumerate(zip(out, ref)):
                if not torch.equal(bits(x), bits(y)):
                    bad[j] += 1
                    if first[j] is None:
                        first[j] = dict(
                            iteration=i + 1,
                            bytes=(bits(x) != bits(y)).sum().item(),
                            max_abs=(x.detach().float() - y.float()).abs().max().item(),
                        )
        del out
    emit(
        dict(
            operation=name,
            trials=n,
            shapes=[list(x.shape) for x in ref],
            dtypes=[str(x.dtype) for x in ref],
            different_from_first=bad,
            first=first,
        )
    )
    print("B", name, bad[:8], sum(bad), flush=True)


def isolate(tr, batch, emit):
    b = tr.model.transformer.blocks[-1]
    captured = {}
    hooks = []
    modules = dict(
        rms=b.ff_norm, gemm=b.ff_proj, swiglu=b.act, embedding=tr.model.transformer.wte
    )

    def store(name, x, y):
        if name not in captured:
            captured[name] = [v.detach().clone() for v in x]

            def save(g):
                captured[name].append(g.detach().clone())

            y.register_hook(save)

    for name, m in modules.items():
        hooks.append(
            m.register_forward_hook(lambda m, x, y, key=name: store(key, x, y))
        )
    orig = b.flash_attn_func

    def flash(q, k, v, **kwargs):
        o = orig(q, k, v, **kwargs)
        store("attention", (q, k, v), o)
        return o

    b.flash_attn_func = flash
    loss = tr.loss_fn

    def loss_capture(x, y, **kw):
        if "ce" not in captured:
            captured["ce"] = (x.detach().cpu(), y.detach().cpu(), kw)
        return loss(x, y, **kw)

    tr.loss_fn = loss_capture
    params = list(tr.model.parameters())
    initial = [p.detach().clone() for p in params]
    clip = tr.optim.clip_grads_and_collect_metrics

    def capture_clip(*args, **kwargs):
        captured["grads"] = [p.grad.clone() for p in params]
        return clip(*args, **kwargs)

    tr.optim.clip_grads_and_collect_metrics = capture_clip
    tr.train_step(batch)
    for hook in hooks:
        hook.remove()
    for p, x in zip(params, initial):
        p.data.copy_(x)
    tr.optim.state.clear()
    torch.cuda.empty_cache()
    q, k, v, g = captured["attention"]
    inputs = [x.requires_grad_() for x in (q, k, v)]
    for det in (False, True):

        def att():
            y = flash_attn_func(*inputs, causal=True, dropout_p=0.0, deterministic=det)
            return [y, *torch.autograd.grad(y, inputs, g)]

        probe("attention_det_" + str(det), att, emit)
    for name, m in modules.items():
        x, dy = captured[name]
        args = list(m.parameters())
        if x.is_floating_point():
            args.insert(0, x.requires_grad_())

        def f():
            with torch.autocast("cuda", dtype=torch.bfloat16):
                y = m(x)
            return [y, *torch.autograd.grad(y, args, dy)]

        probe(name, f, emit)

    def norm():
        for p, g in zip(params, captured["grads"]):
            p.grad = g.clone()
        result = clip(
            1, collect_param_metrics=False, process_group=tr.dist_model.process_group
        )
        return [result["total_grad_norm"], *[p.grad for p in params]]

    probe("clip", norm, emit)

    def adam():
        for p, x in zip(params, initial):
            p.data.copy_(x)
        tr.optim.state.clear()
        tr.optim.step()
        return [
            *params,
            *[tr.optim.state[p][k] for p in params for k in ["exp_avg", "exp_avg_sq"]],
        ]

    probe("adamw", adam, emit)
    torch.cuda.empty_cache()
    x, y, kw = captured.pop("ce")
    x = x.cuda().requires_grad_()
    y = y.cuda()

    def ce():
        with torch.autocast("cuda", dtype=torch.bfloat16):
            l, _ = loss(x, y, **kw)
            l = l / (96 * 2048)
        return [l, *torch.autograd.grad(l, x)]

    probe("fused_ce", ce, emit)
