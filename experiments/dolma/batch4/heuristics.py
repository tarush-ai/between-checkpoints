from arithmetic import *


def patterns(a):
    i, j, z = a.T
    return np.stack(
        [
            i % 2 == 0,
            j % 2 == 0,
            i % 10 == 0,
            j % 10 == 0,
            i < 150,
            j < 150,
            i % 3 == 0,
            j % 3 == 0,
            i == 0,
            j == 0,
            i % 10 < 5,
            j % 10 < 5,
        ],
        1,
    )


def pairs(a, k, op):
    bins = collections.defaultdict(lambda: [[], []])
    for r, inside in zip(a, patterns(a)[:, k]):
        i, j, z = map(int, r)
        borrow = (
            any(i % v < j % v for v in [10, 100])
            if op == "-"
            else (i % j == 0 if op == "/" else False)
        )
        bins[(len(str(i)), len(str(j)), z, borrow)][int(inside)].append(r)
    return np.array([p for out, ins in bins.values() for p in zip(ins, out)])


def select(m, a, op):
    x, t = prompts(a, op, 0)
    p = []
    with torch.enable_grad():

        def hook(i, o, y, v, *rest):
            v.retain_grad()
            p.append(v)

        y = m(x, hook, hidden=m.w["wte.weight"][x].requires_grad_())[:, -1]
        z = m.logits(y)
        (
            z.gather(1, t[:, None]).sum()
            - z.masked_fill(torch.arange(z.shape[1])[None, :] == t[:, None], -torch.inf)
            .max(1)
            .values.sum()
        ).backward()
        g = torch.cat([(v[:, -1] * v.grad[:, -1]).detach() for v in p], 1)
        act = torch.cat([v[:, -1].detach() for v in p], 1)
    options = []
    for k in range(patterns(a).shape[1]):
        match = pairs(a, k, op)
        if len(match) < 10:
            continue
        lookup = {tuple(r): j for j, r in enumerate(a)}
        u, v = torch.tensor([[lookup[tuple(r)] for r in pair] for pair in match]).T
        score = (g[u] - g[v]).mean(0).clamp(min=0) * (
            (act[u] - act[v]).mean(0).abs() / (act.std(0) + 1e-7)
        ).clamp(max=1)
        rank = score.argsort(descending=True)[:16]
        options.append((float(score[rank].sum()), k, rank.tolist()))
    return max(options) if options else None


def evaluate(m, a, op, H):
    x, t = prompts(a, op, 0)

    def hook(i, o, y, v, *rest):
        idx = [j % 1536 for j in H if j // 1536 == i]
        if idx:
            y[:, -1] -= F.linear(v[:, -1, idx], m.layer(i, "ff_out")[:, idx])

    z = m.logits(m(x, hook)[:, -1])
    return (z.argmax(1) != t).float().view(-1, 2)


if __name__ == "__main__":
    for op, name in [("*", "mul"), ("/", "div")]:
        raw = read(name)["0"]
        m = Decoder(29052)
        tr = np.array(raw["hits"])[:512]
        choice = select(m, tr, op)
        print(name, choice, flush=True)
        write(name + "lock", choice)
        test = screen(m, np.array(raw["test"]), op, 0)
        if choice:
            _, k, H = choice
            a = pairs(test, k, op)[:512]
            print(len(test), len(a), flush=True)
            write(name + "pairs", dict(n=len(test), pairs=a))
            if len(a) < 2:
                continue
            for step in [29052, 29042]:
                m = Decoder(step)
                base, edit, ctrl = [
                    evaluate(m, a.reshape(-1, 3), op, h)
                    for h in [[], H, [j // 1536 * 1536 + (j + 711) % 1536 for j in H]]
                ]
                q = edit - ctrl
                write(
                    name + str(step),
                    dict(
                        base=ci(base),
                        edit=ci(edit),
                        ctrl=ci(ctrl),
                        excess=ci(q[:, 0] - q[:, 1]),
                        paired=ci((edit - base)[:, 0] - (edit - base)[:, 1]),
                    ),
                )
