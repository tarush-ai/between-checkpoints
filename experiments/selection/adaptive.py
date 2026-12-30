"""The price path may inspect timings and sizes only."""

import subprocess
import torch
from runtime import ten, tick, timed, finite
from instrumentation import finish
from manifest import require


def sample_telemetry():
    try:
        return list(
            map(
                int,
                subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=temperature.gpu,clocks.sm",
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    timeout=4,
                )
                .strip()
                .split(","),
            )
        )
    except Exception:
        return None


def measure(p, measured, ops, samples):
    from search import shuffle, sample

    full = p.mode != "core" or (
        p.task == "M019"
        and p.m.name in ("dolma60", "pythia70", "bhanu98", "mojo162", "cerebras111")
    )
    warm = 3 if full else 1
    result = dict(
        samples=samples,
        full=full,
        warm=warm,
        microbatches=measured.length() // 32,
        rounds=[],
        decisions=[],
        nested_ms=[],
        tariff={},
        check={},
        stable=False,
    )
    for i in range(23 if full else 11):
        tick()
        seq = shuffle(ops, *p.key, "timing", i)
        telemetry = sample_telemetry()
        result["rounds"].append([telemetry, seq])
        for op in seq:
            _, t = timed(lambda op=op: sample(measured, op))
            samples[op].append(t)
            result["nested_ms"].append([i, op, finish()])
        n = i + 1 - warm
        if n not in ((10, 20) if full else (3, 6, 10)):
            continue
        t = ten([[x[0] for x in samples[k][warm:]] for k in ops], dtype=torch.float64)
        finite(t)
        require(bool((t > 0).all()), "event positivity")
        q = t.quantile(ten([0.25, 0.5, 0.75], dtype=t.dtype), dim=1)
        cv = t.std(1) / t.mean(1)
        drift = (
            t[:, -(n // 2) :].quantile(0.5, dim=1) / t[:, : n // 2].quantile(0.5, dim=1)
            - 1
        ).abs()
        trouble = []
        if bool((cv > 0.05).any()):
            trouble.append("dispersion")
        if bool((drift > 0.05).any()):
            trouble.append("drift")
        records = [r[0] for r in result["rounds"][warm:]]
        if None in records:
            trouble.append("no telemetry")
        else:
            x = ten(records, dtype=t.dtype)
            if bool((x[:, 0].max() - x[:, 0].min()) >= 5):
                trouble.append("temperature")
            if bool((x[:, 1].max() - x[:, 1].min()) > 0.1 * x[:, 1].quantile(0.5)):
                trouble.append("clock")
        # Cap from random + k of every route, shared costs cancel. Bound
        # each prefix separately using the same edit price in cap and denominator.
        counts = []
        for j in range(5, len(ops)):
            limits = []
            for a, b in ((0, 2), (2, 0)):
                others = q[a, 5:].sum() - q[a, j]
                rem = q[a, 0] - q[b, 1:3] + 8 * others
                lower = rem / q[0, j]
                upper = rem / q[2, j]
                endpoint = (
                    torch.minimum(lower, upper)
                    if a == 0
                    else torch.maximum(lower, upper)
                )
                limits.append(
                    ((8 + endpoint) / len(p.routes)).floor().clamp_min(0).long()
                )
            if bool((limits[0] != limits[1]).any()):
                trouble.append(ops[j] + " prefix")
            counts.append(torch.stack(limits).tolist())
        result["decisions"].append(
            dict(
                n=n, extend=trouble, cv=cv.tolist(), drift=drift.tolist(), prefix=counts
            )
        )
        if full:
            if n == 20:
                base = t[:, :10].quantile(0.5, dim=1)
                check = t[:, 10:].quantile(0.5, dim=1)
                result["tariff"] = dict(zip(ops, base.tolist()))
                result["check"] = dict(zip(ops, check.tolist()))
                result["stable"] = bool(((check / base - 1).abs() <= 0.05).all())
        elif not trouble or n == 10:
            result["tariff"] = dict(zip(ops, q[1].tolist()))
            break
    return result
