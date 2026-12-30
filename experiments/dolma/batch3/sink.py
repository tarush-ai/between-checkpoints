from common import *


def test(m, x, choice=None):
    scores = []
    rows = []

    def hook(i, old, y, p, A, q, k, h, v):
        nonlocal prev
        if i and (choice is None or i == choice[0]):
            W = m.layer(i - 1, "ff_out").T
            Q = m.layer(i, "att_proj")[:384] * m.layer(i, "attn_norm")
            z = old[:, -1]
            t = x.shape[1]
            freq = torch.outer(
                torch.arange(1 - t, 1).float(), 10000 ** (-torch.arange(16) / 16)
            ).repeat(1, 2)
            K = k * freq.cos() + torch.cat([-k[..., 16:], k[..., :16]], -1) * freq.sin()
            V = (
                F.linear(
                    old * rms(old) * m.layer(i, "attn_norm"),
                    m.layer(i, "att_proj")[768:],
                )
                .view(len(x), t, 12, 32)
                .transpose(1, 2)
            )
            for j in range(12) if choice is None else [choice[1]]:
                O = m.layer(i, "attn_out")[:, 32 * j : 32 * j + 32]

                def calc(b):
                    a = (
                        (b * rms(b))
                        @ Q[32 * j : 32 * j + 32].T
                        @ K[:, j].transpose(1, 2)
                        / 32**0.5
                    ).softmax(-1)
                    return a[:, :, 0], ((a @ V[:, j]) @ O.T).norm(dim=-1)

                if choice is None:
                    with torch.enable_grad():
                        b = z[:, None].clone().requires_grad_()
                        mass, n = calc(b)
                        g = [
                            torch.autograd.grad(val.sum(), b, retain_graph=True)[0][
                                :, 0
                            ]
                            for val in [mass, -n / n.detach().mean()]
                        ]
                    s = torch.stack([((grad @ W.T) * prev).mean(0) for grad in g])
                    scores.append(s.min(0).values)
                else:
                    u = choice[2]
                    d = prev[:, u, None] * W[u]
                    idx = torch.randperm(
                        1536, generator=torch.Generator().manual_seed(37)
                    )
                    r = F.normalize(W[idx[idx != u][:16]], dim=1)
                    b = torch.cat(
                        [
                            z[:, None],
                            (z - d)[:, None],
                            z[:, None] - d.norm(dim=1)[:, None, None] * r,
                        ],
                        1,
                    )
                    mass, n = calc(b)
                    torch.testing.assert_close(
                        mass[:, 0], A[:, j, -1, 0], atol=2e-5, rtol=1e-4
                    )
                    rows.append(
                        torch.stack(
                            [
                                v
                                for a in [mass, n]
                                for v in [
                                    a[:, 0],
                                    a[:, 1],
                                    a[:, 2:].mean(1),
                                    a[:, 0] - a[:, 1],
                                    a[:, 2:].mean(1) - a[:, 1],
                                ]
                            ],
                            1,
                        )
                    )
        prev = p[:, -1]

    prev = None
    m(x, hook)
    return torch.stack(scores) if choice is None else rows[0]


a = fresh()
m = Decoder(29052)
s = test(m, a[:64, :32])
c = list(map(int, np.unravel_index(s.argmax().item(), (15, 12, 1536))))
c[0] += 1
write("sink_lock", [c, s.max().item()])
for step in [29052, 29042]:
    m = Decoder(step)
    z = torch.cat([test(m, b, c) for b in a[64:320, :32].split(32)])
    print(c, step, stats(z))
    write("sink" + str(step), dict(ci=stats(z), data=z.tolist()))
