"""Sequential measured held service. No search entry points."""

import torch

from banks import load
from decoder import writes
from inference import flags, independent_flags
from manifest import ARMS, KS, METHODS, digest, require, tag
from runtime import blob, fetch, finite, timed


def arms(m, e):
    result = [{}, {}]
    for r in ("head", "unit"):
        w = m.H if r == "head" else m.U
        rec = e["selection"][r]
        group = rec["nominee"] + rec["peers"][0]
        require(
            len(set(group)) == 3 and len({j // w for j in group}) == 1,
            "bad held controls",
        )
        edits = [(r, *divmod(j, w)) for j in group]
        result[1][edits[0]] = 1.0
        result.extend([{key: 0.0} for key in edits] + [{}])
    return result


def forward(m, batch, interventions):
    blocks = []
    for x, mask, c in zip(*(v.split(32) for v in batch)):
        choices = []
        signals = []
        for j, edit in enumerate(interventions):
            z, o = m(x, mask, edit, capture=j == 0)
            finite(z)
            choices.append(
                torch.stack([z.gather(1, c), z.log_softmax(1).gather(1, c)], -1)
            )
            if j == 0:
                for candidate in (
                    interventions[2:5] + interventions[6:9]
                    if len(interventions) > 1
                    else []
                ):
                    r, i, u = next(iter(candidate))
                    v = o[r][i]
                    signals.append(
                        torch.stack(
                            [
                                v[:, u, 0] if r == "unit" else v[:, u].norm(dim=1),
                                writes(m, r, i, v)[:, u],
                            ],
                            -1,
                        )
                    )
        blocks.append(
            (torch.stack(choices, 1), torch.stack(signals, 1) if signals else None)
        )
    out = {
        "answers": torch.cat([v[0] for v in blocks]).view(
            512, 2, 2, len(interventions), 2, 2
        ),
        "choice": batch[2].view(512, 2, 2, 2),
    }
    if blocks[0][1] is not None:
        out["signals"] = torch.cat([v[1] for v in blocks]).view(512, 2, 2, 6, 2)
    return out


def margin(data):
    y = data["answers"]
    finite(y)
    a = y[..., 0, 1].double() - y[..., 1, 1].double()
    require(
        bool(
            ((a - (y[..., 0, 0].double() - y[..., 1, 0].double())).abs() <= 1e-4).all()
        ),
        "orientation",
    )
    return a


def identity(m, t, panel, a, k, book, seal, e, revision):
    row = book["banks"][panel + "." + t]
    return dict(
        key=[m, t, panel, a, k],
        seal=seal,
        revision=revision,
        input=row["files"][m],
        draw=row["draw"],
        candidate=digest(e),
        arms=list(ARMS) if e["status"] == "observed" else ["clean"],
    )


def evaluate(m, t, panel, book, base, entries, out, seal, revision):
    batch = load(base, book, m.name, panel, t)
    from manifest import put

    # Publish a separate behavioral receipt before any risky intervention.
    data, elapsed = timed(lambda: forward(m, batch, [{}]))
    clean = margin(data)[..., 0]
    n = (clean[:, :, 0] > 0).all(1).long().sum()
    key = tag(m.name, t, panel, "behavior")
    receipt = put(
        out / (key + ".json"),
        dict(
            model=m.name,
            task=t,
            panel=panel,
            revision=revision,
            source=book["banks"][panel + "." + t]["draw"],
            seal=seal,
            ms=elapsed,
            competent=int(n),
            total=512,
            evidence=blob(out / (key + ".safetensors"), data),
        ),
    )
    index = {}
    for a in METHODS:
        for k in KS:
            e = entries[tag(a, k)]
            lookup = identity(m.name, t, panel, a, k, book, seal, e, revision)
            edits = arms(m, e) if e["status"] == "observed" else [{}]
            data, ms = timed(lambda edits=edits: forward(m, batch, edits))
            x = margin(data)
            require(torch.equal(x[..., 0], clean), "changed shared competence")
            if len(edits) == 10:
                f, _ = flags(x)
                require(torch.equal(f, independent_flags(x)), "indicator discrepancy")
            name = tag(*lookup["key"])
            index[name] = dict(
                behavior=receipt,
                identity=lookup,
                sha=blob(out / (name + ".safetensors"), data),
                ms=ms,
            )
    return index


def audited(row, out, expected, batch):
    require(row["identity"] == expected, "arm/site revision or draw mismatch")
    from manifest import sha, read

    base = tag(*expected["key"][:3], "behavior")
    control = out / (base + ".json")
    require(sha(control) == row["behavior"], "behavior receipt")
    ref = read(control)
    require(
        ref["source"] == expected["draw"]
        and ref["seal"] == expected["seal"]
        and ref["revision"] == expected["revision"],
        "behavior identity",
    )
    clean = fetch(out / (base + ".safetensors"), ref["evidence"])
    path = out / (tag(*expected["key"]) + ".safetensors")
    data = fetch(path, row["sha"])
    require(
        torch.equal(data["choice"].flatten(0, 2), batch[2])
        and data["answers"].shape == (512, 2, 2, len(expected["arms"]), 2, 2),
        "answer join",
    )
    if len(expected["arms"]) == 10:
        finite(data["signals"])
        require(data["signals"].shape == (512, 2, 2, 6, 2), "signal layout")
    result = margin(data)
    require(torch.equal(result[..., 0], margin(clean)[..., 0]), "behavior control")
    return result
