"""Prospective paired NI probabilities, conditional on the common generator."""

import torch as t
from runtime import ten
from manifest import FAMILY
from inference import tables, N


def plan():
    result = {}
    tab = tables()

    def fp(x):
        return ten(x, dtype=t.float64)

    a, b = t.triu_indices(N + 1, N + 1, device="cuda")
    b = N - b
    k = t.stack((a, b, N - a - b), 1).double()
    logc = t.lgamma(fp(N + 1)) - t.lgamma(k + 1).sum(1)
    for alpha in (0.05, 0.025):
        cp = tab[alpha, FAMILY]
        lower = cp[a] + cp[N - b] - 1
        rows = []
        for discord in (0, 0.01, 0.05, 0.1, 0.2, 0.4):
            for diff in (-0.05, -0.025, 0, 0.01, 0.025, 0.05, 0.1, 0.2):
                if abs(diff) > discord:
                    continue
                p = fp([(discord + diff) / 2, (discord - diff) / 2, 1 - discord])
                prob = (logc + t.xlogy(k, p).sum(1)).exp()
                assert bool((prob.sum() - 1).abs() < 1e-10)
                rows.append(
                    dict(
                        discord=discord,
                        true_delta=diff,
                        strict=float(prob[lower > 0].sum()),
                        C=float(prob[lower >= -0.05].sum()),
                        U=float(prob[lower >= -0.025].sum()),
                    )
                )
        result[str(alpha)] = dict(
            N=N,
            FAMILY=FAMILY,
            zero_discord_limit=float(1 - cp[N]),
            min_n_C_U=(fp(alpha / (2 * FAMILY)).log() / t.log1p(-fp([0.05, 0.025])))
            .ceil()
            .long()
            .tolist(),
            observed_min_C_U=[int((cp > p).nonzero()[0]) for p in (0.5, 0.05)],
            paired_power=rows,
        )
    return result
