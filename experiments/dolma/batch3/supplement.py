from transfer3 import *

choice = max(load("transfer_lock"))
for step in [29052, 29042]:
    m = Decoder(step)
    V = vectors(m)
    out = []
    for j in range(3):
        row = choice[3][j][2]
        p, t = prompts(256, 128, j)
        v, s = make(V[j], row)
        # A different cyclic derangement, using the same sets of answers.
        alt = []
        for k, r in enumerate(lists[144:192]):
            demo = lists[(np.arange(6) + k * 6) % 144]
            alt.append(
                "".join(
                    fmt(d, 0) + " " + target(demo[(l + 3) % 6], j) + "\n"
                    for l, d in enumerate(demo)
                )
                + fmt(r, 0)
            )
        h = get(m, alt)[1].mean(0)
        b = torch.stack(
            [
                (
                    v1.view(12, 32)[:, None, :]
                    * m.layer(i, "attn_out").view(384, 12, 32).permute(1, 0, 2)
                ).sum(-1)
                for i, v1 in enumerate(h)
            ]
        ).flatten(0, 1)
        null = make((b, V[j][1]), row)[0]
        tests = [v, match(v, null), match(v, b[row[4]].sum(0))]
        z = torch.stack([evaluate(m, p, t, 2, d)[:, 0] for d in tests], 1)
        out.append(stats(torch.cat([z, z[:, :1] - z[:, 1:]], 1)))
    print(step, out, flush=True)
    write("shuffle" + str(step), out)
