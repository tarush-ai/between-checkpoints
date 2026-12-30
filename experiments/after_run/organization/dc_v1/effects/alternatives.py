"""D112–116, D118 and D120. Retain separate sampling strata and exact vocabulary cells."""
import torch as t

from . import clean, scores
from .guard import require, on_device, finite, Unsupported


def temperature(base, changed):
    """Hindsight temperature-only approximation. A global additive shift cancels."""
    x = base.double() - base.double().mean(-1, keepdim=True)
    y = changed.double() - changed.double().mean(-1, keepdim=True)
    scale = (x*y).sum(-1, keepdim=True) / x.square().sum(-1, keepdim=True).clamp_min(1e-24)
    return scale.clamp_min(0)*x


def decompositions(state, bank, native, edited, program, operands, target, full):
    """Predict deletion from intact. Partition alone is a term, never a normalized law."""
    from .edits import run
    z, q = native["logits"], edited["logits"]
    h, k = native["hidden"], edited["hidden"]
    layer = program[0]["layer"]
    if any(item["layer"] != layer for item in program):
        raise Unsupported("direct displacement requires one boundary")
    port = (layer, "boundary")
    port0 = native["trace"][port]
    port1 = edited["trace"][port]
    local = clean.rows(port1-port0, bank["score"])
    d0, d1 = clean.radius(h), clean.radius(k)
    half = run(state, bank, program, operands, .5)["logits"]
    laws = dict(full_suffix=q, raw=clean.project(state, k, t.ones_like(d0)),
                temperature=temperature(z, q), radius_only=clean.project(state, h, d1),
                fixed_radius=clean.project(state, k, d0), direct=clean.project(state, h+local),
                direct_fixed=clean.project(state, h+local, d0),
                half=half, twice_half=2*half.double()-z)
    for step in (.001, .00025):
        plus, minus = [run(state, bank, program, operands, s)["logits"] for s in (step, -step)]
        laws[f"tangent_{step}"] = z.double() + (plus.double()-minus.double())/(2*step)
    partition = z.double().logsumexp(1)-q.double().logsumexp(1)
    raw_shift = (z.double()-q.double()).gather(1, target[:, None])[:, 0]
    result = {}
    for name, estimate in laws.items():
        baseline = clean.project(state, h, t.ones_like(d0)) if name == "raw" else z
        result[name] = dict(change=scores.movement(baseline, estimate, target, full),
                            tv_error=scores.movement(estimate, q, target)["tv"])
    return dict(arms=result, target_logit_change=raw_shift,
                partition_only_logp_change=-partition, direction="intact minus edited",
                partition_is_distribution=False)


def interval(on, off, target, dates, *, stratum, inclusion, middle, log_floor,
             probability_floor=1e-5, excess_floor=.001, complete=False):
    """T × site × vocabulary, on=present. Report partial visits without imputing peaks."""
    finite(on, off, inclusion)
    on_device(on.device, target, dates)
    require(stratum in ("uniform", "selected", "excess_only", "target_shift", "quiet"),
            "sampling stratum")
    require(on.ndim == 3 and on.shape == off.shape and on.shape[:2] == target.shape,
            "paired full visits")
    tlen, n, width = on.shape
    require(tlen >= 2 and dates.shape == (tlen,) and (dates.diff() > 0).all()
            and (target == target[0]).all(), "same ordered sites")
    require(((inclusion > 0) & (inclusion <= 1)).all() and inclusion.shape == (n,), "sampling weights")
    require(0 < middle[0] < middle[1] < 1 and min(log_floor, probability_floor, excess_floor) > 0,
            "frozen strata and floors")
    if complete:
        require(tlen == 21 and (dates.diff() == 1).all(), "incomplete 20-update window")
    pair = scores.movement(on.flatten(0, 1), off.flatten(0, 1), target.flatten())
    metrics = {}
    for k in ("tv", "excess", "utility", "probability_change", "conditional_tv",
              "unconditional_complement", "rank_gain", "kl_on_off", "kl_off_on"):
        x = pair[k].reshape(tlen, n).double()
        inc = x.diff(dim=0).abs()
        departure = (x-x[0]).abs()
        metrics[k] = dict(values=x, start=x[0], delta=x-x[0], peak=departure.amax(0),
                          peak_step=dates[departure.argmax(0)], end=departure[-1],
                          span=x.amax(0)-x.amin(0), path=inc.sum(0),
                          median_abs_increment=inc.quantile(.5, dim=0))
    lp = on.double().log_softmax(-1).gather(2, target[..., None])[..., 0]
    base = lp[0].exp()
    mid = (base >= middle[0]) & (base < middle[1])
    tiny = metrics["probability_change"]["peak"] < probability_floor
    quiet = metrics["utility"]["peak"] < log_floor
    event = metrics["excess"]["peak"] > excess_floor
    return dict(stratum=stratum, inclusion=inclusion, dates=dates, complete=complete, metrics=metrics,
                baseline_probability=base, middle=mid, probability_quiet=tiny, log_quiet=quiet,
                relative_to_entry=metrics["probability_change"]["values"]/base.masked_fill(base==0, t.nan),
                observed_event=event, silent_middle=event & tiny & quiet & mid,
                sparse_miss=event & (metrics["excess"]["end"] <= excess_floor) if complete else None)


def flows(on, off, target, classes, bins, permutations, n_classes):
    """Fixed lexical classes. Every null relabels jointly across prompts and visits."""
    finite(on, off)
    on_device(on.device, target, classes, bins, permutations)
    require(on.shape == off.shape and on.shape[:-1] == target.shape, "site and date grid")
    v = on.shape[-1]
    require(classes.shape == bins.shape == (v,) and permutations.ndim == 2 and
            permutations.shape[1] == v and len(permutations), "class frame")
    scores.indices(classes, n_classes)
    require((permutations.sort(1).values == t.arange(v, device=on.device)).all()
            and (bins[permutations] == bins).all(), "frequency-matched permutations")
    scores.indices(target, v)
    p, q = (z.double().softmax(-1) for z in (on, off))
    temp = temperature(off, on).softmax(-1)

    def pool(x, category):
        # Sorted cumulative segments avoid unordered floating-point atomic sums.
        order = category.argsort(stable=True)
        endpoints = t.searchsorted(category[order], t.arange(n_classes, device=x.device), right=True)
        cs = x.scatter(-1, target[..., None], 0)[..., order].cumsum(-1)
        padded = t.cat([t.zeros_like(cs[..., :1]), cs], -1)
        totals = padded[..., endpoints]
        return totals - t.cat([t.zeros_like(totals[..., :1]), totals[..., :-1]], -1)

    delta = p-q
    return dict(initial_mass=pool(p, classes), signed=pool(delta, classes),
                positive=pool(delta.relu(), classes), negative=pool((-delta).relu(), classes),
                temperature=pool(temp-q, classes),
                null=t.stack([pool(delta, classes[perm]) for perm in permutations]))


def select(on, off, target, frequency_bin, legal, *, quiet_floor, rank_caliper, log_caliper):
    """One source prefix per row. No second-context input. Retain unmatched rows."""
    finite(on, off)
    on_device(on.device, target, frequency_bin, legal)
    require(on.shape == off.shape == legal.shape and on.ndim == 2 and legal.dtype == t.bool
            and target.shape == (len(on),)
            and frequency_bin.shape == (on.shape[1],), "alternative frame")
    require(quiet_floor > 0 and rank_caliper >= 0 and log_caliper > 0, "alternative calipers")
    scores.indices(target, on.shape[1])
    lp, lq = scores.distribution(on), scores.distribution(off)
    change = lp.exp()-lq.exp()
    allowed = legal.scatter(1, target[:, None], False)
    hi = change.masked_fill(~allowed, -t.inf).argmax(1, keepdim=True)
    lo = change.masked_fill(~allowed, t.inf).argmin(1, keepdim=True)
    ranks = (-lq).argsort(stable=True).argsort(stable=True)
    distance = (lq-lq.gather(1, hi)).abs()
    match = (allowed & (frequency_bin == frequency_bin[hi]) & (change.abs() <= quiet_floor)
             & (distance <= log_caliper) & ((ranks-ranks.gather(1, hi)).abs() <= rank_caliper))
    match = match.scatter(1, hi, False).scatter(1, lo, False)
    quiet = distance.masked_fill(~match, t.inf).argmin(1, keepdim=True)
    token = t.cat([hi, lo, quiet], 1)
    value = change.gather(1, token)
    ok = match.any(1) & (value[:, 0] > quiet_floor) & (value[:, 1] < -quiet_floor)
    return dict(tokens=token.masked_fill(~ok[:, None], -1), supported=ok,
                expected=value.masked_fill(~ok[:, None], t.nan), original_target=target,
                source_rank=scores.rank(off, token).masked_fill(~ok[:, None], -1),
                source_log_effect=(lp-lq).gather(1, token).masked_fill(~ok[:, None], t.nan),
                roles=["promoted", "demoted", "quiet"])


def challenge(call, prediction_receipt, bank_id):
    """Cross the role boundary with a sealed manifest reference only."""
    require(prediction_receipt and bank_id, "sealed alternatives required")
    return call("transfer.compile", dict(v=1, bank=bank_id, predictions=prediction_receipt,
                kind="alternative_successors", roles=["promoted", "demoted", "quiet"],
                forbid_answer_in_prefix=True, preserve_denominator=True))


def verify_challenge(prediction, answers, prefixes, valid, effects, supported, frequency, original):
    """Full new-context answer grid F × 3. Retain abstentions and failed predictions."""
    on_device(answers.device, prediction, prefixes, valid, effects, supported, frequency, original)
    require(answers.shape == prediction["tokens"].shape == effects.shape == frequency.shape
            == original.shape == supported.shape and prefixes.shape[:2] == answers.shape and
            valid.shape == prefixes.shape, "reveal grid")
    ok = prediction["supported"][:, None] & supported
    require(((answers == prediction["tokens"]) | ~ok).all(), "alternative label drift")
    require(not ((prefixes == answers[..., None]) & valid & ok[..., None]).any(), "copied answer")
    complete = ok.all(1)
    return dict(supported=ok, complete=complete, utility=effects,
                ordered=(effects[:, 0] > effects[:, 2]) & (effects[:, 2] > effects[:, 1]) & complete,
                gap=effects[:, 0]-effects[:, 2],
                errors={k: (effects-x).abs().masked_fill(~ok, t.nan) for k, x in
                        (("transfer", prediction["source_log_effect"]), ("frequency", frequency),
                         ("original", original), ("zero", t.zeros_like(effects)))})


def forecast_errors(predictions, actual, costs, support, *, floor, candidate=None):
    """Compare sealed forecasts on identical support, with zero-change included."""
    finite(actual, *predictions.values())
    on_device(actual.device, support)
    require(set(costs) == set(predictions) and len(set(costs.values())) == 1 and
            all(x.shape == actual.shape for x in predictions.values()) and
            support.shape == actual.shape and support.dtype == t.bool and floor > 0, "matched forecast")
    require("zero" not in predictions, "reserved null")
    errors = {k: (x-actual).abs().masked_fill(~support, t.nan)
              for k, x in dict(predictions, zero=t.zeros_like(actual)).items()}
    result = dict(truth=actual, errors=errors, support=support, material=actual.abs() > floor)
    if candidate is not None:
        require(candidate in predictions, "preselected candidate")
        rivals = {k: v for k, v in errors.items() if k != candidate}
        best = t.stack([x.nanmean() for x in rivals.values()]).amin()
        # Descriptive on the supplied equal-weight frame. Use paired family bounds
        # against every rival for a scientific decision, including zero change.
        result.update(best_baseline=best, relative_gain=1-errors[candidate].nanmean() /
                      best.masked_fill(best <= floor, t.nan),
                      paired_five_percent={k: .95*x-errors[candidate] for k, x in rivals.items()})
    return result


def swaps(a, b, target, probes, projection, utility_gap, tolerance):
    """D120 features from a target-matched writer pair on the same initial host."""
    on_device(a.device, b, target, probes, projection, utility_gap)
    z = scores.movement(a, b, target)
    p, q = scores.distribution(a), scores.distribution(b)
    scores.indices(probes, a.shape[-1])
    require(utility_gap.shape == z["utility"].shape and tolerance > 0, "pair matching")
    return dict(matched=utility_gap.abs() < tolerance, verification_tv=z["tv"],
                conditional=z["conditional_tv"], projection=projection,
                entropy=(q.exp()*q-p.exp()*p).sum(1), probes=(p-q).gather(1, probes),
                log_gap=z["utility"])

def receiver_predictors(cube, metric="excess"):
    """D116 at one source interval. 000→001 holds both old host and message."""
    require(metric in ("conditional_tv", "excess", "tv", "probability_change", "utility"),
            "factorial movement metric")
    arms = cube["cells"]
    baseline = arms["000"]["movement"][metric]
    on_device(baseline.device, cube)
    f = {key: arms[key]["movement"][metric]-baseline for key in arms}
    return dict(sender=f["100"], host=f["010"], suffix=f["001"], observed=f["111"],
                residual=f["111"]-f["100"]-f["010"]-f["001"], support=cube["supported"])


def fit_telemetry(features, outcome, eligible, ridge, feature_costs, budget):
    """Fit separate linear predictors for predeclared sets with equal acquisition budgets."""
    finite(outcome, *features.values())
    on_device(outcome.device, eligible)
    require(outcome.ndim == 1 and eligible.shape == outcome.shape and eligible.dtype == t.bool
            and eligible.sum() >= 2 and ridge > 0, "training frame")
    require(set(features) == set(feature_costs) and budget > 0 and
            all(c == budget for c in feature_costs.values()), "unmatched telemetry budget")
    models = {}
    for name, data in features.items():
        require(data.ndim == 2 and len(data) == len(outcome), "feature alignment")
        x, y = data[eligible].double(), outcome[eligible].double()
        center = x.mean(0)
        scale = x.std(0).clamp_min(1e-12)
        x = (x-center)/scale
        penalty = t.eye(x.shape[1], device=x.device, dtype=x.dtype)*ridge
        beta = t.linalg.solve(x.T @ x + penalty, x.T @ (y-y.mean()))
        models[name] = dict(center=center, scale=scale, beta=beta, intercept=y.mean())
    return models


def predict_telemetry(models, features):
    require(features and set(models) == set(features), "predictor identities")
    on_device(next(iter(features.values())).device, models, features)
    return {k: (features[k].double()-m["center"])/m["scale"] @ m["beta"] + m["intercept"]
            for k, m in models.items()}
