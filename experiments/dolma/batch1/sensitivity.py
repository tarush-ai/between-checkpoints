from common import *

choice = json.loads((D / "output_choices.json").read_text())
for step in [29052, 29042]:
    m = Decoder(step)
    results = {}
    x = fresh()[768:1024, :64]
    z = torch.cat([m(b[:, :63])[:, -1] for b in x.split(16)])
    w = F.normalize(m.layer(15, "ff_out").T)
    logits = m.logits(z)

    def ranks(y):
        return 1 + (y > y.gather(1, x[:, 63:])).sum(1).float()

    base = ranks(logits)
    top = logits.topk(10).indices

    def ranktest(j):
        y = m.logits(z + w[j] * choice["dose"])
        rank = ranks(y)
        a = y.gather(1, top)
        inv = (a[:, :, None] < a[:, None, :]).triu(1).sum((1, 2)) / 45
        return torch.stack([inv, (rank.log() - base.log()).abs(), rank - base], 1)

    ctrl = torch.stack([ranktest(j) for j in choice["controls"]]).mean(0)
    results["rank_control"] = ci(ctrl)
    for j in [445, 881]:
        q = ranktest(j)
        results[str(j)] = dict(actual=ci(q), vs_control=ci(q - ctrl))
    # Interchange only the contribution from position 12, with identical earlier context.
    data = []
    for seed in range(901, 905):
        rng = np.random.default_rng(seed)
        a = torch.tensor(
            np.stack(
                [rng.choice(np.arange(2, 50254), 25, replace=False) for _ in range(32)]
            )
        )
        ids = torch.cat([torch.full((32, 1), 50279), a[:, :24], a[:, :12]], 1)
        donor = ids.clone()
        donor[:, 12] = a[:, 24]

        def run(b, replacement=None, head=None):
            vals = {}

            def hook(i, old, x, p, A, q, k, h, v):
                if i == 5:
                    val = F.linear(
                        old[:, 12] * rms(old[:, 12]) * m.layer(i, "attn_norm"),
                        m.layer(i, "att_proj")[768:],
                    )
                    vals["v"] = val
                    if replacement is not None:
                        s = slice(32 * head, 32 * head + 32)
                        delta = (replacement[:, s] - val[:, s]) * A[
                            :, head, 13, 12, None
                        ]
                        x[:, 13] = mlp(
                            m,
                            i,
                            h[:, 13] + F.linear(delta, m.layer(i, "attn_out")[:, s]),
                        )
                if i == 6:
                    vals["match"] = A[:, 11, -1, 13]
                if i == 8 and head == -1:
                    x[:, -1] = mlp(
                        m,
                        i,
                        h[:, -1]
                        - F.linear(
                            v[:, -1, 160:192], m.layer(i, "attn_out")[:, 160:192]
                        ),
                    )

            out = m.logits(m(b, hook)[:, -1])
            return (
                vals["v"],
                vals["match"],
                out.log_softmax(1).gather(1, a[:, 12:13]).flatten(),
            )

        val, clean, lp = run(ids)
        other, broken, _ = run(donor)
        _, patch, _ = run(ids, other, 10)
        _, control, _ = run(ids, other, 8)
        _, noop, _ = run(ids, val, 10)
        torch.testing.assert_close(clean, noop, atol=0.0001, rtol=0.001)
        _, _, ablate = run(ids, head=-1)
        data.append(
            torch.stack(
                [
                    clean - broken,
                    clean - patch,
                    clean - control,
                    control - patch,
                    lp - ablate,
                ],
                1,
            )
        )
    results["induction"] = ci(torch.cat(data))
    print(step, results, flush=True)
    write("sensitivity" + str(step), results)
