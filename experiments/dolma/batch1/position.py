from common import *
import inspect

# Only change the origin used to construct RoPE angles.
src = inspect.getsource(Decoder.__call__)
import textwrap

exec(
    textwrap.dedent(src)
    .replace("__call__", "shifted")
    .replace(
        "torch.arange(t, device=device).float()",
        "torch.arange(t, device=device).float()+128",
    )
)
positions = [4, 8, 16, 32, 64, 96]


def features(b, mode, shift=False, selection=None):
    profiles = []
    for pos in positions:
        ids = torch.cat([b[:, : pos - 3], b[:, -4:]], 1)
        if mode == "homogeneous":
            ids[:] = b[:, -1:]
        if mode == "eos":
            ids[:, -5] = 50279
        if mode == "first":
            ids[:, 0] = 50279
        if mode == "period":
            ids[:, -5] = 15
        if mode == "random":
            ids[:, :-4] = b[:, :-4][:, : pos - 3].flip(1)
        acts = []

        def observe(i, old, x, p, *args):
            if selection is None:
                acts.append(p[:, -1].clone())
            else:
                for l, u in selection:
                    if i == l:
                        acts.append(p[:, -1, u : u + 1].clone())

        (shifted if shift else Decoder.__call__)(m, ids, observe)
        profiles.append(torch.cat(acts, 1))
    return torch.stack(profiles, 1)


m = Decoder(29052)
a = features(panel()[32:64, :128], "natural")
score = a.mean(0).var(0) / a.flatten(0, 1).var(0)
sel = sorted(set([divmod(int(u), 1536) for u in score.topk(4).indices] + [(6, 1198)]))
ref = torch.stack([a[:, :, i * 1536 + j].mean(0) for i, j in sel])
write("position_choices", dict(positions=positions, units=sel, profile=ref.tolist()))
for step in [29052, 29042]:
    m = Decoder(step)
    data = {}
    for mode in ["natural", "first", "eos", "period", "random", "homogeneous", "shift"]:
        z = torch.cat(
            [
                features(b, mode, mode == "shift", sel)
                for b in fresh()[384:512].split(16)
            ]
        )
        if mode == "natural":
            base = z
        data[mode] = {}
        for k, ((l, u), r) in enumerate(zip(sel, ref)):
            x = z[:, :, k]
            q = x.mean(0)
            data[mode][f"{l}.{u}"] = dict(
                profile=q.tolist(),
                corr=float(torch.corrcoef(torch.stack([q, r]))[0, 1]),
                contrast=ci(x[:, r.argmax()] - x[:, r.argmin()], 0.05 / len(sel)),
                delta_max=float((x - base[:, :, k]).abs().max()),
            )
        print(
            step,
            mode,
            [(k, round(v["corr"], 3), v["contrast"][0]) for k, v in data[mode].items()],
            flush=True,
        )
    write("position" + str(step), data)
