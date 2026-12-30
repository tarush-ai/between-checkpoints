"""Fixed panel measurement. Raw per-document statistics stay in ignored storage."""

import datetime as dt, time, traceback, sys, subprocess, os
from pathlib import Path
import torch
import torch.nn.functional as F
import numpy as np
import json
from decoder import Decoder, steps, device, panel, qualify, rms
from releases import cache, HERE, repo
from prepare import digest

out = cache / "outputs"
out.mkdir(exist_ok=True)


def stamp():
    return dt.datetime.now(dt.timezone.utc).isoformat()


def save(name, records):
    np.savez_compressed(
        out / (name + ".npz"),
        **{k: v.cpu().numpy() if torch.is_tensor(v) else v for k, v in records.items()},
    )


def load(step):
    return Decoder(step)


def sink(a):
    t = a.size(-1)
    return a.mean(-2)[..., : t // 2].amax(-1) > 0.30


def pr(x):
    z = x.flatten(0, 1)
    z = z - z.mean(0)
    c = z.T @ z
    return c.trace().square() / c.square().sum()


def controls():
    t = 64
    u = torch.ones(t, t).tril()
    u /= u.sum(-1, keepdim=True)
    a = torch.zeros_like(u)
    a[:, 0] = 1
    assert sink(a) and not sink(u)
    assert not sink(torch.full((64, 64), 0.30, dtype=torch.float64))
    assert pr(torch.eye(5).unsqueeze(0)).allclose(torch.tensor(4.0))
    assert pr(torch.arange(8.0).reshape(1, 4, 2)).allclose(torch.tensor(1.0))


def sinks(m, ids):
    result = []

    def obs(i, old, x, p, A, *rest):
        flag = sink(A)
        if i == 0:
            a = A[0].double().cpu().numpy()
            assert np.array_equal(
                flag[0].cpu().numpy(),
                (a.sum(1)[:, : a.shape[-1] // 2] > a.shape[-1] * 0.3).any(1),
            )
        result.append(flag)

    m(ids, obs)
    return torch.stack(result, 1)


def coupling(m, i, h, p):
    up, gate = (m.layer(i, "ff_proj") * m.layer(i, "ff_norm")).chunk(2)
    v = m.layer(i, "ff_out").T
    inv = rms(h)
    r = h * inv
    g = F.linear(r, gate)
    u = F.linear(r, up)
    c = F.silu(g)
    b = u * g.sigmoid() * (1 + g * (1 - g.sigmoid()))

    def slope(w):
        return (
            b * (w * gate).sum(1)
            + c * (w * up).sum(1)
            - (b * g + c * u) * F.linear(r, w) / 384
        ) * inv

    y = slope(v)
    if i == 7:
        z = h[0, 0].double()

        def f(x):
            return (x * rms(x) @ up[0].double()) * F.silu(x * rms(x) @ gate[0].double())

        eps = 1e-4
        diff = (f(z + eps * v[0].double()) - f(z - eps * v[0].double())) / (2 * eps)
        torch.testing.assert_close(diff, y[0, 0, 0].double(), atol=2e-4, rtol=0.002)
    return torch.stack(
        [
            y.mean((0, 1)),
            (y * p.square()).sum((0, 1)) / p.square().sum((0, 1)).clamp_min(1e-20),
            slope(v[torch.randperm(len(v), device=device)]).mean((0, 1)),
        ]
    )


def geometry(m, ids):
    data = []
    couplings = []
    spikes = []
    lag = []

    def observe(i, old, x, p, A, q, k, h, heads):
        def metrics(t):
            f = torch.outer(
                torch.arange(t.size(2), device=device).float(),
                10000 ** (-torch.arange(16, device=device) / 16),
            ).repeat(1, 2)
            rot = t * f.cos() + torch.cat((-t[..., 16:], t[..., :16]), -1) * f.sin()
            return [pr(v.transpose(1, 2).flatten(2)) for v in (t, rot)]

        data.append(
            torch.stack(
                [
                    *metrics(q),
                    *metrics(k),
                    -(A * A.clamp_min(1e-30).log()).sum(-1).mean(),
                ]
            )
        )
        couplings.append(coupling(m, i, h, p))
        spikes.append(
            torch.cat(
                [x.abs().amax(1), x.abs().flatten(1).median(-1).values[:, None]], 1
            )
        )
        lag.append(
            torch.stack([A.diagonal(-l, dim1=-2, dim2=-1).mean(-1) for l in (1, 2, 3)])
        )

    m(ids, observe)
    return dict(
        geometry=torch.stack(data),
        coupling=torch.stack(couplings),
        peaks=torch.stack(spikes),
        lag=torch.stack(lag),
    )


def matrices(m):
    for i in range(16):
        yield from m.layer(i, "att_proj").chunk(3)
        yield m.layer(i, "attn_out")
        yield from m.layer(i, "ff_proj").chunk(2)
        yield m.layer(i, "ff_out")


def spectra(m, final):
    values = []
    for w, ref in zip(matrices(m), final):
        s = torch.linalg.svdvals(w)
        s = s / s.sum()
        values.append(
            torch.stack(
                [
                    F.cosine_similarity(s, ref[1], dim=0),
                    F.cosine_similarity(w.flatten(), ref[0].flatten(), dim=0),
                    F.cosine_similarity(s.flip(0), ref[1], dim=0),
                ]
            )
        )
    return torch.stack(values).reshape(16, 7, 3)


def predict(m, x):
    return torch.cat([m.logits(y).argmax(-1) for y in x.split(2)])


def traces(m, ids):
    pairs = []

    def obs(i, old, x, *rest):
        pairs.append((old, x))

    x = m(ids, obs)
    return pairs, predict(m, x)


def ratios(pairs):
    def mag(x):
        return x.square().mean(-1, keepdim=True).sqrt()

    return [mag(a - b) / (mag(b) + 1e-8) for a, b in pairs]


def bypass(m, ids, other=None):
    pairs, base = traces(m, ids)
    rs = ratios(pairs)
    stats = []
    for i in range(1, 15):
        a, b = pairs[i]

        def compare(y):
            pred = predict(m, m(ids, start=i + 1, hidden=y))
            return (pred != base).float().mean(1)

        cols = [compare(a), rs[i].mean((1, 2))]
        if other is not None:
            delta = (a - b) * (torch.minimum(rs[i], other[i]) / rs[i].clamp_min(1e-12))
            cols.extend(compare(b + gamma * delta) for gamma in (0.25, 0.5, 0.75, 1.0))
            cols.append(compare(b + delta.roll(1, -1)))
            assert compare(b).sum() == 0
        stats.append(torch.stack(cols))
    return torch.stack(stats)


def context(m, x):
    def loss(batch):
        y = m(batch)
        return F.cross_entropy(
            m.logits(y[:, [48, 498]]).transpose(1, 2),
            batch[:, [49, 499]],
            reduction="none",
        )

    return torch.cat([loss(b) for b in x.split(8)])


def run(step, final, ref_ratios, ids):
    start = stamp()
    t = time.monotonic()
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    m = load(step)
    audit = qualify(m)
    torch.manual_seed(1713)
    ev = ids[288:]
    records = geometry(m, ev[:64, :64])
    records["spectra"] = spectra(m, final)
    records["context"] = context(m, ev[:128, :512])
    records["bypass"] = bypass(m, ev[:18, :256], ref_ratios.get(step))
    for mode in (
        ["natural", "short", "long", "eos", "shuffle"] if step >= 29042 else ["natural"]
    ):
        x = ev[:, : {"short": 32, "long": 128}.get(mode, 64)].clone()
        if mode == "eos":
            x[:, 0] = 50279
        if mode == "shuffle":
            x = x.gather(1, torch.rand(x.shape, device=device).argsort(1))
        records["sink_" + mode] = torch.cat([sinks(m, b) for b in x.split(32)])
    save(str(step), records)
    audit.update(
        start=start,
        finish=stamp(),
        seconds=time.monotonic() - t,
        peak=torch.cuda.max_memory_allocated() if device == "cuda" else None,
        sha256=digest(out / f"{step}.npz"),
    )
    (out / f"{step}.json").write_text(json.dumps(audit, indent=2))
    print(step, audit["seconds"], flush=True)


@torch.inference_mode()
def main():
    controls()
    ids = panel()
    m = load(29052)
    qualify(m)
    final = [(w, torch.linalg.svdvals(w)) for w in matrices(m)]
    anchor = load(2500)
    qualify(anchor)
    a = ratios(traces(anchor, ids[288:306, :256])[0])
    b = ratios(traces(m, ids[288:306, :256])[0])
    for step in [29052, 29042] + [s for s in sorted(steps) if s < 29042]:
        run(step, final, {29052: a, 29042: a, 2500: b}, ids)


if __name__ == "__main__":
    main()
