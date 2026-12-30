from live import *


def spectrum(m, prev, first):
    W = torch.stack([m.layer(i, "attn_out") for i in range(16)])
    matrices = [W, torch.stack([m.layer(i, "ff_out") for i in range(16)])]
    spec = []
    norm = []
    motion = []
    for j, a in enumerate(matrices):
        s = (
            torch.linalg.eigvalsh(a.double() @ a.double().mT)
            .clamp_min(0)
            .sqrt()
            .flip(1)
        )
        spec.append(s / s.sum(1, True))
        norm.append(a.flatten(1).norm(dim=1))
        motion.append(
            torch.stack(
                [
                    (unit(a.flatten(1)) - unit(b[j].flatten(1))).norm(dim=1)
                    for b in (prev or matrices, first or matrices)
                ]
            )
        )
    return matrices, dict(
        spec=torch.cat(spec), norm=torch.cat(norm), motion=torch.cat(motion, 1)
    )


def reader(m, X, anchor):
    # paired reader/writer and norm-nearest cyclic derangement
    rows = []
    cores = []
    vectors = []

    def hook(i, o, x, p, A, q, k, h, v):
        h = h.flatten(0, 1)
        p = p.flatten(0, 1)
        U, G = (m.layer(i, "ff_proj") * m.layer(i, "ff_norm")).chunk(2)
        W = m.layer(i, "ff_out").T
        vectors.append(torch.stack([unit(U), unit(G), unit(W)]))
        r = rms(h)
        z = h * r
        u, g = F.linear(z, torch.cat([U, G])).chunk(2, -1)
        f = F.silu(g)
        fp = g.sigmoid() * (1 + g * (1 - g.sigmoid()))
        order = W.norm(dim=1).argsort()
        null = W[order.roll(1)[order.argsort()]]

        def slope(V):
            dz = (z @ V.T) / 384
            return r * (
                f * ((U * V).sum(1) - u * dz) + u * fp * ((G * V).sum(1) - g * dz)
            )

        a = slope(W)
        b = slope(null) * W.norm(dim=1) / null.norm(dim=1)
        core = a[:512].mean(0).abs().topk(16).indices
        cores.append(core)
        ids5 = torch.stack([core if anchor is None else anchor[i], core]).flatten()

        def select(t):
            return t[512:, ids5]

        ac = select(a)
        bc = select(b)
        pc = select(p)
        wc = W[ids5]
        sign = a[:512, ids5].mean(0).sign()
        cap = ac.abs().quantile(0.99, dim=0)
        e = pc.square()
        ec = e.minimum(e.quantile(0.99, dim=0))

        def docs(t):
            return t.reshape(len(X) - 8, 64, 2, 16).mean(1)

        # exact scalar self-write f(h +/- eps f W) using RMS quadratic
        H = h[512:]
        Z = H @ wc.T / 384

        def finite(t):
            delta = t * pc
            scale = (
                r[512:].reciprocal().square()
                + 2 * delta * Z
                + delta.square() * wc.square().mean(1)
            ).rsqrt()

            def project(L):
                return (H @ L[ids5].T + delta * (wc * L[ids5]).sum(1)) * scale

            return project(U) * F.silu(project(G))

        fd = (finite(0.01).square() - finite(-0.01).square()) / 0.04
        rows.append(
            torch.stack(
                [
                    docs(t)
                    for t in [
                        ac,
                        bc,
                        ac * e,
                        bc * e,
                        e,
                        ac.clamp(-cap, cap),
                        ac.clamp(-cap, cap) * ec,
                        ec,
                        fd,
                        ac / wc.norm(dim=1),
                        bc / wc.norm(dim=1),
                        sign.expand_as(ac),
                    ]
                ]
            )
        )

    m(X, hook)
    return torch.stack(cores), torch.stack(vectors), torch.stack(rows)


if __name__ == "__main__":
    X = torch.tensor(np.load("panel.npy"), dtype=torch.long)
    prev = first = None
    anchor, V, _ = reader(Decoder(29052), X[:9], None)
    save("anchor", anchor)
    for step in sorted(steps):
        m = Decoder(step)
        prev, record = spectrum(m, prev, first)
        if first is None:
            first = prev
        core, v, rows = reader(m, X[:72], anchor)
        base, d = drift(m, X[72:120, :32])
        np.savez_compressed(
            f"t{step}",
            **record,
            core=core,
            cos=(v * V).sum(-1),
            reader=rows,
            logits=base,
            depth=d,
        )
        print(step, flush=True)
