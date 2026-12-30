from groups import attrib, graph, spans, evals, passes
from common import *


def data():
    x = fresh()[320:1344, :16].clone()
    for i, a in enumerate(x[:256]):
        tail = enc(
            [" it was", " I found", " he is", " they saw"][i % 4]
            + (" an" if i < 128 else " a")
        )
        a[-len(tail) :] = torch.tensor(tail)
    return x


if __name__ == "__main__":
    x = data()
    m = Decoder(29052)
    a = attrib(m, x)
    groups, hubs, f = graph(a)
    ranks = {}
    for g in groups:
        for s in spans(g):
            count = np.isin(a, s).sum(1)
            ranks[s] = (count[:128].mean() - count[128:].mean()) / len(s) ** 0.5
    trials = []
    for c in sorted(ranks, key=ranks.get, reverse=True)[:35]:
        z = evals(m, x[:24], c, hubs)
        trials.append([int(passes(z).sum()), c, z.mean(0).tolist(), ranks[c]])
    print(sorted(trials, reverse=True)[:3])
    write("article_search", dict(trials=trials, hubs=hubs, frequencies=f.tolist()))
