"""CUDA-only inferential engine. FP64 sign checks and two independent tail inversions."""

import torch

from manifest import FAMILY, require
from runtime import D, finite, idx, ten

N = 512


def flags(m, dose=0.02):
    require(
        m.is_cuda
        and tuple(m.shape) == (N, 2, 2, 10)
        and m.dtype in (torch.float32, torch.float64),
        "margin layout",
    )
    finite(m)
    m = m.double()
    clean = m[..., 0]
    require(
        bool(((m[..., [1, 5, 9]] - clean[..., None]).abs() <= 1e-4).all()), "restore"
    )
    c = (clean[:, :, 0] > 0).all(1)
    ds = []
    details = {}
    for j, r in ((2, "head"), (6, "unit")):
        loss = clean - m[..., j]
        ex = m[..., j + 1 : j + 3].mean(-1) - m[..., j]
        spec = loss[:, :, 0] - loss[:, :, 1].abs()
        ds.append(
            ((loss[:, :, 0] >= dose) & (ex[:, :, 0] >= dose) & (spec >= dose)).all(1)
        )
        details.update({r + "_loss": loss, r + "_matched": ex, r + "_specific": spec})
    return torch.stack((c, *ds, c & ds[0], c & ds[1]), 1), details


def independent_flags(m, dose=0.02):
    a = m.double().unbind(3)
    c = (a[0][:, 0, 0] > 0) & (a[0][:, 1, 0] > 0)
    d = []
    for i in (2, 6):
        checks = []
        for s in (0, 1):
            q = a[i][:, s, 0]
            checks.extend(
                [
                    a[0][:, s, 0] - q >= dose,
                    (a[i + 1][:, s, 0] + a[i + 2][:, s, 0]) / 2 - q >= dose,
                    a[0][:, s, 0] - q - (a[0][:, s, 1] - a[i][:, s, 1]).abs() >= dose,
                ]
            )
        d.append(torch.stack(checks).all(0))
    return torch.stack([c, *d, c & d[0], c & d[1]], 1)


def lookup(alpha=0.05, family=FAMILY):
    require(alpha in (0.025, 0.05) and family in (1, 2, FAMILY), "unregistered family")
    k = idx(N + 1).double()
    logc = torch.lgamma(k[-1] + 1) - torch.lgamma(k + 1) - torch.lgamma(N - k + 1)
    lo = torch.zeros_like(k)
    hi = torch.ones_like(k)
    for _ in range(53):
        p = ((lo + hi) / 2)[:, None]
        logmass = logc + k * p.log() + (N - k) * torch.log1p(-p)
        tail = logmass.masked_fill(k[None, :] < k[:, None], -torch.inf).logsumexp(1)
        below = tail < ten(alpha / (2 * family), dtype=torch.float64).log()
        lo = torch.where(below, p[:, 0], lo)
        hi = torch.where(below, hi, p[:, 0])
    require(bool((lo[1:] > lo[:-1]).all() and lo[0] == 0), "bound monotonicity")
    return lo


def audit_table(alpha, family):
    # Binomial coefficients by product recurrence. Reverse tail polynomial
    # evaluated directly in probability space, with no lgamma or logsumexp.
    k = idx(N + 1).double()
    coef = torch.cat((k.new_ones(1), ((N + 1 - k[1:]) / k[1:]).cumprod(0)))
    a = torch.zeros_like(k)
    b = torch.ones_like(k)
    for _ in range(54):
        x = (a + b) * 0.5
        pmf = coef * (x[:, None] ** k) * ((1 - x[:, None]) ** (N - k))
        prob = torch.triu(pmf).sum(1)
        lt = prob < alpha / (2 * family)
        a = torch.where(lt, x, a)
        b = torch.where(lt, b, x)
    return a


def tables():
    out = {}
    for alpha, family in ((0.05, FAMILY), (0.025, FAMILY), (0.05, 1), (0.05, 2)):
        x = lookup(alpha, family)
        require(
            torch.allclose(x, audit_table(alpha, family), rtol=0, atol=2e-11),
            "independent tail check",
        )
        out[alpha, family] = x
    return out


def estimate(y, table, ref=None):
    require(
        y.is_cuda
        and y.dtype == torch.bool
        and y.shape == (N, 5)
        and table.shape == (N + 1,)
        and table.device == y.device
        and table.dtype == torch.float64,
        "score input",
    )

    def rate(v):
        count = v.long().sum(0)
        return torch.stack((count.double() / N, table[count], 1 - table[N - count]), 1)

    if ref is None:
        return rate(y)
    require(
        ref.shape == y.shape and ref.dtype == y.dtype and ref.device == y.device, "pair"
    )
    return rate(y & ~ref) - rate(ref & ~y)[:, [0, 2, 1]]


def diagnostics(y, x, details, key, template):
    unique, inv, cnt = key.unique(return_inverse=True, return_counts=True)
    w = cnt[inv].double().reciprocal()

    def avg(v):
        return v.double().mean(0).tolist()

    signs = x[:, :, 0, 0] > 0
    result = dict(
        unique=len(unique),
        mass=float(cnt.max() / N),
        unique_rate=((w[:, None] * y).sum(0) / len(unique)).tolist(),
        per_side=avg(signs),
        both_wrong=float((x[:, :, 0, 0] < 0).all(1).double().mean()),
        one_pass=float((signs.sum(1) == 1).double().mean()),
        repetition=float(((x[:, 0, 0, 0] * x[:, 1, 0, 0]) < 0).double().mean()),
        leave_template_out=[
            avg(y[template != j]) if bool((template != j).any()) else None
            for j in (0, 1)
        ],
        conditional=avg(y[y[:, 0], 3:]) if bool(y[:, 0].any()) else None,
        signed={
            k: v.double()
            .quantile(ten([0.05, 0.5, 0.95], dtype=torch.float64), dim=0)
            .tolist()
            for k, v in details.items()
        },
    )
    return result


def resource_bootstrap(blocks, alpha=0.025):
    # Matched repeated timing blocks, dimensions block x comparator x resource.
    from runtime import gen

    require(blocks.is_cuda and blocks.ndim == 3 and len(blocks) >= 10, "paired blocks")
    finite(blocks)
    n = len(blocks)
    g = gen("paired resource", n)
    values = torch.cat(
        [
            blocks[torch.randint(n, (500, n), device=D, generator=g)].double().mean(1)
            for _ in range(200)
        ]
    )
    tail = alpha / (2 * blocks[0].numel())
    return values.quantile(ten([tail, 1 - tail], dtype=torch.float64), dim=0)
