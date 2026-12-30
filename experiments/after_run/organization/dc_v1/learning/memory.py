"""Equal-next AdamW construction and strict kernel falsification (D041–042)."""
from .restore import bits, cuda, parameters, require, same_map, Unsupported


def feasibility(m, v, t, beta1, beta2):
    """Cauchy bound for a zero-initialized finite history. Not a reachability proof."""
    import torch
    cuda(m, v)
    require(t > 0 and 0 < beta1 < 1 and 0 < beta2 < 1, "noninvertible recurrence")
    index = torch.arange(t, device=m.device, dtype=torch.float64)
    # Evaluate the combined geometric factor directly to avoid 0/0 at late ages.
    ratio = (beta1 * beta1 / beta2) ** index
    capacity = (1-beta1)**2 / (1-beta2) * ratio.sum() * v.double()
    slack = capacity - m.double().square()
    ok = (v >= 0) & slack.isfinite() & (slack >= 0)
    if t == 1:
        ok &= slack == 0
    return dict(feasible=ok, slack=slack, reachability="unproven")


def forecast(theta, m, v, grad, t, group):
    """Real-arithmetic prediction, with actual post-clip gradient and step t+1."""
    cuda(theta, m, v, grad)
    b1, b2 = group["betas"]
    require(group["eps"] > 0 and group["lr"] > 0 and t >= 0, "Adam recipe")
    g = grad.double()
    m1 = b1*m.double() + (1-b1)*g
    v1 = b2*v.double() + (1-b2)*g.square()
    count = g.new_tensor(t+1)
    denominator = (v1 / (1-b2**count)).sqrt() + group["eps"]
    update = -group["lr"] * (theta.double()*group["weight_decay"] +
                              m1 / (1-b1**count) / denominator)
    return dict(delta=update, m=m1, v=v1, denominator=denominator)


def invert(theta, m, v, grad, t, group, next_v, mask):
    """Solve the epsilon-adjusted ratio equation, then invert both moment updates."""
    import torch
    cuda(next_v, mask)
    require(next_v.shape == mask.shape == theta.shape and mask.dtype == torch.bool
            and mask.any() and (next_v[mask] >= 0).all(), "alternative variance")
    b1, b2 = group["betas"]
    base = forecast(theta, m, v, grad, t, group)
    new_v = torch.where(mask, next_v.double(), base["v"])
    denom = (new_v / (1-b2**grad.new_tensor(t+1, dtype=torch.float64))).sqrt() + group["eps"]
    new_m = base["m"] * denom / base["denominator"]
    prior_m = torch.where(mask, ((new_m - (1-b1)*grad.double())/b1).to(m.dtype), m)
    prior_v = torch.where(mask, ((new_v - (1-b2)*grad.double().square())/b2).to(v.dtype), v)
    diagnostic = feasibility(prior_m[mask], prior_v[mask], t, b1, b2)
    if not diagnostic["feasible"].all() or not (prior_v[mask] != v[mask]).all():
        raise Unsupported("infeasible or rounded-away incoming moment alternative")
    return prior_m, prior_v, diagnostic


def snapshot(tr):
    params = parameters(tr)
    def collect(name):
        return {k: tr.optim.state[p][name].detach().clone() for k,p in params.items()}
    return dict(weights={k: p.detach().clone() for k,p in params.items()},
                buffers={k: p.detach().clone() for k,p in tr.model.named_buffers()},
                m=collect("exp_avg"), v=collect("exp_avg_sq"),
                steps={k: tr.optim.state[p]["step"].to(p.device).clone() for k,p in params.items()})


def exact(left, right, name, mask):
    """Norm, allclose and equality ignoring the sign of zero are insufficient."""
    for field in ("weights", "buffers", "steps"):
        same_map(left[field], right[field], field)
    for field in ("m", "v"):
        require(list(left[field]) == list(right[field]), "moment order")
        for key, a in left[field].items():
            b = right[field][key]
            if key != name:
                require(bits(a, b), "unintended moment")
                continue
            require(bits(a[~mask], b[~mask]), "off-mask moment change")
            if field == "v":
                require((a[mask] != b[mask]).all(), "intended difference disappeared")


def run(world, receipt, states):
    """Two scratch pairs. Compare *before* allowing the divergent second update."""
    from .control import child, arm_id
    from .native import measured
    tx = world.request["treatment"]
    pred = world.request["predictions"]
    require(world.start > 0 and world.request["clock"]["horizon"] == 2 and
            world.pin["sealed_before_reveal"] and pred["sign"] in (-1, 1) and
            world.pin["moment_receipt"] == pred["receipt"], "collision registration")
    name = tx["parameter"]
    if name not in world.pin["moment_coordinates"]:
        raise Unsupported("unapproved parameter")
    import torch
    mask, candidate, direction, envelope = world.runtime.moment_edit(tx["moment_descriptor"])
    cuda(mask, candidate, direction, envelope)
    require(mask.dtype == torch.bool and direction.shape == mask.shape and
            not direction[~mask].any() and direction.norm() > 0 and (envelope >= 0).all(),
            "projection geometry")
    k = world.start + 1
    first, second, observations, predictions = {}, {}, {}, {}
    for label in ("unaltered", "alternative"):
        with child(world, receipt, arm_id(world, {"memory": label})) as session:
            def patch(tr, params, info, raw):
                p = params[name]
                st = tr.optim.state[p]
                m, v, diagnostic = invert(p, st["exp_avg"], st["exp_avg_sq"], p.grad,
                                    k-1, tr.optim.param_groups[0], candidate, mask)
                st["exp_avg"].copy_(m)
                st["exp_avg_sq"].copy_(v)
                world.stage("feasibility", diagnostic)

            result = measured(world, session, k, arm=label, retain=True,
                              before_step=patch if label == "alternative" else None)
            if label == "unaltered":
                require(result["state"] == states[k], "first ordinary kernel")
                g1 = result["gradient"]
                raw1 = result["raw"]
                first_forward = result["forward"]
                clip1 = result["native_clip"]
            else:
                same_map(g1, result["gradient"], "first gradient")
                same_map(raw1, result["raw"], "first preclip gradient")
                require(bits(clip1, result["native_clip"]) and first_forward == result["forward"],
                        "first forward or clip")
            first[label] = snapshot(session.trainer)
            if label == "alternative":
                exact(first["unaltered"], first[label], name, mask)

            def predict(tr, params, info, raw):
                gradients = {n: p.grad.detach().clone() for n,p in params.items()}
                if label == "alternative":
                    same_map(observations["gradient"], gradients, "second gradient")
                    same_map(observations["raw"], raw, "second preclip gradient")
                    require(bits(observations["clip"], info["native_clip"]) and
                            bits(observations["CE"], info["CE"]) and
                            observations["forward"] == info["forward"], "next pre-update parity")
                else:
                    observations.update(gradient=gradients, raw=raw, clip=info["native_clip"],
                                        CE=info["CE"], forward=info["forward"])
                p = params[name]
                st = tr.optim.state[p]
                predictions[label] = forecast(p, st["exp_avg"], st["exp_avg_sq"], p.grad, k,
                                              tr.optim.param_groups[0])["delta"]
                world.stage("pre_step_prediction", dict(arm=label, delta=predictions[label],
                            norm=predictions[label].norm(), step=k+1, registration=pred["receipt"]))

            later = measured(world, session, k+1, arm=label, before_step=predict)
            if label == "unaltered":
                require(later["state"] == states[k+1], "second ordinary kernel")
            second[label] = parameters(session.trainer)[name].detach().double().clone()
    actual = second["alternative"] - second["unaltered"]
    expected = predictions["alternative"] - predictions["unaltered"]
    signed = (actual * direction.double()).sum()
    error = (actual - expected).abs()
    world.stage("collision", dict(actual=actual, expected=expected, error=error, projection=signed,
                envelope_pass=(error <= envelope).all(), sign_pass=signed * pred["sign"] > 0,
                norm_only=predictions["alternative"].norm() - predictions["unaltered"].norm(),
                reachability="unproven"))
    return dict(equal_next=True, intended_moments=True, second_gradient=True,
                reachability="unproven", horizon=2, disposable=True)

