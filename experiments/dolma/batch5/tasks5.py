from live import *
import time

torch.backends.cudnn.allow_tf32 = False
if device == "cuda":
    torch.set_default_device("cuda")
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
frames = [
    [
        "In the hallway, {} and {} were talking. {} handed a book to",
        "The {} beside the {}",
    ],
    [
        "In the courtyard, {} and {} were talking. {} handed a letter to",
        "The {} next to the {}",
    ],
    [
        "The two teammates, {} and {}, were waiting. {} said hello to",
        "The {} across from the {}",
    ],
]


def data(r, t):
    rng = np.random.default_rng(528)
    a = names()
    rng.shuffle(a)
    b = [w for w in load("../nouns") if w not in ["river", "fence", "rock"]]
    rng.shuffle(b)
    sl = [slice(0, 20), slice(20, 56), slice(56, 92)][r]
    items = np.array(a[:184]).reshape(-1, 2)[sl].tolist() if t == 0 else b[sl]
    p = []
    targets = []
    for item in items:
        if t == 0:
            for x, y in [item, item[::-1]]:
                for s, o in [(x, y), (y, x)]:
                    p.append(frames[r][0].format(x, y, s))
                    targets.append([token(o), token(s)])
        else:
            for d in ["", "s"]:
                for s in ["", "s"]:
                    p.append(
                        frames[r][1].format(item + s, ["river", "fence", "rock"][r] + d)
                    )
                    targets.append([token("is"), token("are")][:: -1 if s else 1])
    return items, list(map(enc, p)), torch.tensor(targets)


def layer(k):
    return k - 192 if k >= 192 else k // 12


class Test:
    def __init__(self, m, r, t):
        self.items, p, y = data(r, t)
        self.l = Live(m, p)
        self.m = m
        self.n = len(p)
        self.primary = [[153], [151, 186]][t]
        self.dir = (
            m.w["ff_out.weight"][y[:, 0]] - m.w["ff_out.weight"][y[:, 1]]
        ) * m.w["ln_f.weight"]
        self.act = {}
        self.clean = self.eval([{}], self.act)[0]
        torch.testing.assert_close(
            self.clean,
            (self.l.out * rms(self.l.out) * self.dir).sum(1),
            atol=0.003,
            rtol=0.0003,
        )

    def proj(self, k, v):
        return F.linear(
            v,
            self.m.layer(layer(k), "ff_out" if k >= 192 else "attn_out")[
                :, slice(None) if k >= 192 else slice(k % 12 * 32, k % 12 * 32 + 32)
            ],
        )

    def eval(self, ed, capture=None, fixed=False):
        def hook(i, v, ff):
            z = v.reshape(len(ed), self.n, -1).clone()
            for j, e in enumerate(ed):
                for k, val in e.items():
                    if (k if k >= 192 else k - k % 12) != i:
                        continue
                    s = slice(None) if ff else slice(k % 12 * 32, k % 12 * 32 + 32)
                    z[j, :, s] = val
            if capture is not None:
                for k, a in enumerate([z[0]] if ff else z[0].split(32, 1)):
                    capture[i + k] = a.clone()
            return z.flatten(0, 1)

        st = 0 if capture is not None else min([layer(k) for e in ed for k in e] or [0])
        z = self.l.run5(st, self.l.layers[st][0].repeat(len(ed), 1), hook).reshape(
            len(ed), self.n, 384
        )
        return (z * self.dir * (rms(self.l.out) if fixed else rms(z))).sum(-1)

    def screen(self):
        out = []
        for i in range(16):
            out.append(
                self.clean - self.eval([{k: 0} for k in range(i * 12, i * 12 + 12)])
            )
        return torch.cat(out)

    def candidates(self):
        P = {k: 0 for k in self.primary}
        dam = {}
        hurt = self.eval([P], dam)[0]
        keys = list(range(156, 192)) + list(range(204, 208))
        keys = [k for k in keys if k not in P]

        def direct(k, a):
            return (self.proj(k, a[k]) * self.dir * rms(self.l.out)).sum(1)

        a = torch.stack([direct(k, self.act) for k in keys])
        b = torch.stack([direct(k, dam) for k in keys])
        c, d, f = [
            torch.cat([self.eval(q[j : j + 8]) for j in range(0, len(q), 8)])
            for q in [
                [{k: 0} for k in keys],
                [P | {k: 0} for k in keys],
                [P | {k: self.act[k]} for k in keys],
            ]
        ]
        z = torch.stack(
            [a, b, b - a, hurt - d - (self.clean - c), hurt - f, hurt - d]
        ).mean(-1)
        score = z[[2, 3, 4, 5]].amin(0)
        return dict(
            keys=keys,
            metrics=z,
            backup=[
                keys[j] for j in (score - 10 * (-z[0]).relu()).topk(4).indices.tolist()
            ],
            standing=[
                keys[j]
                for j in torch.stack([-z[0], z[2], z[4]])
                .amin(0)
                .topk(4)
                .indices.tolist()
            ],
        )

    def test(self, lock, sets):
        out = {"clean": self.clean}
        for key, ks in sets.items():
            out[key] = self.clean - self.eval([{k: 0 for k in ks}])[0]
        for mode in ["half", "full", "sham", "reverse"]:
            P = {}
            for k in self.primary:
                a = self.act[k]
                v = a.roll(9, 1)
                P[k] = a * dict(half=0.5, full=0, reverse=1.5, sham=1)[mode]
                if mode == "sham":
                    P[k] += (
                        v
                        * (self.proj(k, a).norm(dim=1) / self.proj(k, v).norm(dim=1))[
                            :, None
                        ]
                    )
            dam = {}
            hurt = self.eval([P], dam)[0]
            out[mode] = hurt
            for k in sorted(set(lock["backup"] + lock["standing"])):
                c, d, f = self.eval([{k: 0}, P | {k: 0}, P | {k: self.act[k]}])
                fixed = self.eval([P, P | {k: self.act[k]}], fixed=True)
                a, b = [
                    (self.proj(k, x[k]) * self.dir * rms(self.l.out)).sum(-1)
                    for x in (self.act, dam)
                ]
                out[mode + str(k)] = torch.stack(
                    [
                        a,
                        b,
                        b - a,
                        hurt - d - self.clean + c,
                        hurt - f,
                        hurt - d,
                        fixed[0] - fixed[1],
                        self.clean,
                        c,
                        hurt,
                        d,
                    ]
                )
        return out


def discover(m):
    from scipy.optimize import linear_sum_assignment

    tests = [Test(m, 0, t) for t in range(2)]
    margins = [a.clean.abs().view(-1, 4).mean(1).cpu().numpy() for a in tests]
    cost = abs(margins[0][:, None] - margins[1])
    i, j = linear_sum_assignment(np.minimum(cost, 0.4))
    sel = cost[i, j] < 0.4
    assert sel.sum() >= 5, (margins, sel.sum())
    lock = []
    sets = []
    for a, ix in zip(tests, [i[sel], j[sel]]):
        score = a.screen().view(192, -1, 4).mean(2)[:, ix.tolist()].mean(1)
        top = [k for k in score.argsort(descending=True)[:12].tolist() if score[k] > 0]
        sets.append(set(top))
        lock.append(
            dict(**a.candidates(), score=score, top=top, matched=ix, items=a.items)
        )
    shared = sets[0] & sets[1]
    return dict(
        lock=lock,
        margins=margins,
        sets=dict(
            shared=sorted(shared),
            io=sorted(sets[0] - shared),
            agr=sorted(sets[1] - shared),
        ),
    )


def bench(m):
    x = torch.tensor(np.load("panel.npy")[120:184], dtype=torch.long)
    a = Test(m, 0, 0)

    def run():
        taps = []

        def hook(i, o, z, p, *args):
            if i in [0, 4, 8, 12, 15]:
                taps.append(p[:, :4, :128].clone())

        y = m.logits(m(x, hook)[:, -1])
        d = m.logits(m(x, bypass=12)[:, -1]) - y
        return dict(
            logits=y,
            taps=torch.stack(taps),
            effect=d,
            clean=a.clean,
            head=a.eval([{153: 0}]),
            internal=a.act[153],
            screen=a.eval([{k: 0} for k in range(144, 156)]),
        )

    run()
    if device == "cuda":
        torch.cuda.synchronize()
    start = time.monotonic()
    z = run()
    if device == "cuda":
        torch.cuda.synchronize()
    sec = time.monotonic() - start
    z = {k: v.cpu().numpy() for k, v in z.items()}
    print(device, sec, flush=True)
    if device == "cpu":
        np.savez("cpu.npz", sec=sec, **z)
        return
    ref = np.load("cpu.npz")
    errs = {}
    for k, v in z.items():
        errs[k] = float(abs(v - ref[k]).max())
        np.testing.assert_allclose(
            v, ref[k], atol=0.002 if k in ["internal", "taps"] else 0.003, rtol=0.0003
        )
    for k in ["clean", "head"]:
        assert np.array_equal(z[k] > 0, ref[k] > 0)
    assert np.array_equal(z["logits"].argmax(1), ref["logits"].argmax(1))
    assert z["screen"].mean(1).argmin() == ref["screen"].mean(1).argmin()
    assert sec < float(ref["sec"])
    save(
        "parity",
        dict(
            cpu=float(ref["sec"]),
            cuda=sec,
            errors=errs,
            torch=torch.__version__,
            gpu=torch.cuda.get_device_name(),
            peak=torch.cuda.max_memory_allocated(),
        ),
    )


if __name__ == "__main__":
    m = Decoder(29052)
    if sys.argv[1] == "bench":
        bench(m)
    elif sys.argv[1] == "lock":
        save("lock", discover(m))
    else:
        g = get("lock")
        step = int(sys.argv[1])
        if step != 29052:
            m = Decoder(step)
        for r in [1, 2]:
            for t in [0, 1]:
                a = Test(m, r, t)
                save(
                    f"e{step}_{r}_{t}",
                    dict(items=a.items, **a.test(g["lock"][t], g["sets"])),
                )
