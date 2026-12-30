"""Direct readout in nats. The first option after permutation is correct."""
import torch as t

from .guard import finite, on_device, require


def indices(rows, width):
    require(rows.dtype == t.long and ((rows >= 0) & (rows < width)).all(), "index outside port")


def labels(bank):
    raw, order = bank["answers"], bank["order"]
    on_device(raw.device, order)
    require(raw.ndim == 2 and order.shape == raw.shape and raw.shape[1] >= 2, "answer table")
    require(order.dtype == t.long and (order.sort(-1).values ==
            t.arange(raw.shape[1], device=raw.device)).all(), "answer permutation")
    require((raw.sort(-1).values.diff(dim=-1) > 0).all(), "duplicate answer")
    return raw.gather(1, order)


def distribution(z):
    finite(z)
    return z.double().log_softmax(-1)


def rank(z, token):
    # Competition ranks, ties share the best rank.
    return t.stack([1 + (z > z.gather(1, i[:, None])).sum(1) for i in token.unbind(1)], 1)


def read(z, options, successor=None, full=False):
    on_device(z.device, options, successor)
    require(z.ndim == options.ndim == 2 and len(z) == len(options) > 0, "score rows")
    indices(options, z.shape[1])
    lp = distribution(z)
    a, loga = z.double().gather(1, options), lp.gather(1, options)
    p = lp.exp()
    out = dict(labels=options, logits=a, logp=loga, probability=loga.exp(),
               log_partition=z.double().logsumexp(1), margin=a[:, 0] - a[:, 1],
               rank=rank(z, options), entropy=-(p * lp).sum(1),
               answer_mass=loga[:, :2].exp().sum(1),
               destination_identifiable=full)
    if a.shape[1] >= 4:
        out["spared"] = a[:, 2] - a[:, 3]
    if successor is not None:
        require(successor.shape == (len(z),), "successor rows")
        indices(successor, z.shape[1])
        out.update(successor=successor, successor_logp=lp.gather(1, successor[:, None])[:, 0],
                   successor_rank=rank(z, successor[:, None])[:, 0])
    if full:
        out.update(vocabulary=z, vocabulary_logp=lp)
    return out


def movement(on, off, target, full=False):
    """Signed on minus off. Softmax the complement directly even at saturation."""
    on_device(on.device, off, target)
    require(on.shape == off.shape and on.ndim == 2 and on.shape[1] > 1, "distribution pair")
    require(target.shape == (len(on),), "one target per score")
    indices(target, on.shape[1])
    lp, lq = distribution(on), distribution(off)
    p, q = lp.exp(), lq.exp()
    delta = p - q
    at = target[:, None]
    y = delta.gather(1, at)[:, 0]
    comp = delta.scatter(1, at, 0.)
    tv = delta.abs().sum(1) / 2
    positive, negative = comp.relu().sum(1), (-comp).relu().sum(1)
    cp, cq = [x.scatter(1, at, -t.inf).softmax(1) for x in (lp, lq)]
    out = dict(target=target, utility=(lp-lq).gather(1, at)[:, 0],
               probability_change=y, rank_gain=(rank(off, at)-rank(on, at))[:, 0],
               tv=tv, unconditional_complement=comp.abs().sum(1)/2,
               conditional_tv=(cp-cq).abs().sum(1)/2, excess=tv-y.abs(),
               positive_complement=positive, negative_complement=negative,
               closure_error=(t.minimum(positive, negative) - (tv-y.abs())).abs(),
               kl_on_off=(p*(lp-lq)).sum(1), kl_off_on=(q*(lq-lp)).sum(1),
               destination_identifiable=full)
    if full:
        out.update(probability_flow=delta, log_flow=lp-lq, conditional_flow=cp-cq)
    return out


def parity(reference, candidate, *, atol, rtol=0.0):
    """Cellwise admission, including unresolved near-zero and worst errors."""
    require(reference.shape == candidate.shape and reference.numel() > 0, "parity dimensions")
    finite(reference, candidate)
    require(atol >= 0 and rtol >= 0, "error policy")
    err = (reference.double() - candidate.double()).abs()
    budget = atol + rtol * reference.double().abs()
    return dict(error=err, budget=budget, worst=err.max(), worst_index=err.flatten().argmax(),
                failed=(err > budget), passed=(err <= budget).all())


def envelope(reference, candidate, floor):
    """Empirical only. One logit sup error bounds log-p and margin drift by twice that."""
    require(floor > 0 and reference.ndim == 2, "numerical floor")
    check = parity(reference, candidate, atol=floor/10)
    single = 2 * check["error"].amax(-1)
    return dict(single=single, paired=2*single, interaction=4*single,
                admissible=single <= floor/5, parity=check, kind="empirical")
