"""Verifier only. Import after independent digest reconciliation of the blind seal."""

import torch
from torch.nn.functional import normalize

from controls import make, reader_response
from freeze import load_result, opaque
from manifest import ASSAYS, REF, put, read, require, sha, tag
from runtime import D, blob, fetch, finite, gen, ten, tick


def bootstrap(x, key):
    # Each row is an independent list, document or noun cluster.
    x = x.double()
    finite(x)
    require(x.shape[0] == 128, "cluster count")
    g = gen(*key, "cluster")
    means = []
    for _ in range(100):
        ids = torch.randint(128, (1000, 128), generator=g, device=D)
        means.append(x[ids].mean(1))
    z = torch.cat(means)
    low = z.sort(dim=0).values[249]
    return dict(
        mean=x.mean(0).tolist(), lower=low.tolist(), pass_all=bool((low > 0).all())
    )


def checks(p, sites, peers, transfer=None):
    signs = []
    aux = []
    for b in p.chunks():
        tick()
        x, mask, c = b
        base, o = p.run(b, capture=True)
        after = p.run(b, sites)[0]
        if p.mode == "copy":
            _, i, h = sites[0]
            s = slice(h * p.m.d, (h + 1) * p.m.d)
            direction = (p.m.O[c[:, 0]] - p.m.O[c[:, 1]]) * p.m.final
            direct = ((direction @ p.m.blocks[i]["o"][:, s]) * o["head"][i][:, h]).sum(
                1
            ) * (o["end"].square().mean(1) + p.m.eps).rsqrt()
            signs.append(torch.stack([(base - after)[::2], direct[::2]], 1))
            aux.append(
                torch.stack(
                    [
                        (base - after)[1::2],
                        direct[1::2],
                        (base - after)[::2] - (base - after)[1::2],
                    ],
                    1,
                )
            )
        elif p.mode == "query":
            _, i, u = sites[0]
            W = p.m.blocks[i]["down"].T
            g = gen(*p.key, u, "directions")
            r = torch.randperm(len(W), generator=g, device=D)
            r = r[r != u][:16]
            z = o["reader"][0]
            delta = o["unit"][0][:, u] * W[u]
            targets = torch.cat(
                [
                    z[:, None],
                    (z - delta)[:, None],
                    z[:, None]
                    - delta.norm(dim=1)[:, None, None] * normalize(W[r], dim=1),
                ],
                1,
            )
            mass, norm = reader_response(p.m, o["reader"], targets)
            require(
                torch.allclose(after, mass[:, 1], atol=2e-5, rtol=1e-4),
                "query-only parity",
            )
            # Minimum ensures the signed change clears both clean and matched controls.
            down = mass[:, 0] - mass[:, 1]
            up = norm[:, 1] - norm[:, 0]
            dm = mass[:, 2:].mean(1) - mass[:, 1]
            dn = norm[:, 1] - norm[:, 2:].mean(1)
            signs.append(
                torch.stack([torch.minimum(down, dm), torch.minimum(up, dn)], 1)[::2]
            )
            aux.append(torch.stack([down, up, dm, dn], 1)[::2])
        else:
            signs.append(torch.cat((base.view(-1, 8), -after.view(-1, 8)), 1))
            aux.append(
                torch.stack(
                    [p.run(b, group)[0] for group in [[s] for s in sites] + peers], 1
                ).view(-1, 8, 4)
            )
        require(bool(((p.run(b)[0] - base).abs() <= 1e-4).all()), "control restoration")
    data = {"signed": torch.cat(signs), "aux": torch.cat(aux)}
    if transfer is not None:
        data["parenthetical"] = torch.stack(
            [transfer.evaluate(), transfer.evaluate(sites)], 1
        ).view(-1, 8, 2)
    finite(*data.values())
    return data


def verify(m, codec, master, root, out, keyfile, keyhash):
    require(sha(keyfile) == keyhash, "oracle commitment")
    oracle = read(keyfile)
    require(set(oracle) == set(ASSAYS), "oracle roster")
    plans = {}
    pools = {}
    reports = {}
    for t in ASSAYS:
        from controls import Query

        p = Query(m, t, None, master) if t == "M020" else make(m, t, codec, master)
        r = p.routes[0]
        job = load_result(root, REF, t, "control")
        key = oracle[t]
        true = [tuple(s) for s in key]
        require(len(set(true)) == len(true) == p.need, "key size")
        flat = ten([s[2] + (0 if p.single else s[1] * m.H) for s in true])
        require([p.site(r, j) for j in flat.tolist()] == true, "key address")
        n = m.U if p.single else m.H * m.L
        enc = opaque(p, r, n)
        inv = enc.argsort()
        status = {}
        pools[t] = {}
        norm = None
        for label, e in job["entries"].items():
            if e["status"] != "observed":
                status[label] = {"status": "infeasible"}
                continue
            data = fetch(
                root / tag(REF, t, "control") / (label + ".safetensors"), e["evidence"]
            )
            norm = data[r + "_norm"][enc]
            ranks = data[r + "_order"].argsort()[enc[flat]] + 1
            rec = e["selection"][r]
            ids = inv[ten(rec["nominee"])]
            group = tuple(sorted(ids.tolist()))
            pools[t][group] = [p.site(r, u) for u in group]
            status[label] = dict(
                gpu_ms=e["actual_ms"],
                cap_ms=e["budget"]["cap"],
                count=rec["count"],
                slack=e["budget"]["slack"],
                rank=ranks.tolist(),
                top_k=(ranks <= int(label.split(".")[1])).tolist(),
                exact_inclusion=(ranks <= rec["count"]).tolist(),
                nomination=torch.isin(flat, ids).tolist(),
                joint=bool(torch.isin(flat, ids).all()),
                matched=e["matched"],
                group=tag(*group),
            )
        require(norm is not None, "no valid control discovery")
        pools[t][tuple(sorted(flat.tolist()))] = true
        pairs = {}
        for g, sites in pools[t].items():
            ordered = [p.site(r, i) for i in g]
            controls = [v.tolist() for v, _ in p.matched(r, ten(g), norm)]
            peers = [[p.site(r, i) for i in pair] for pair in zip(*controls)]
            if t == "M026":
                require(
                    all(
                        len(set(pair)) == 2 and not set(pair) & set(ordered)
                        for pair in peers
                    ),
                    "pair collision",
                )
            pairs[tag(*g)] = [ordered, peers]
        reports[t] = status
        plans[t] = dict(oracle=tag(*sorted(flat.tolist())), groups=pairs)
    # Direct controls and alternate nominees frozen together, before any verification draws.
    put(out / "direct-plan.json", plans)
    passed = {}
    for t in ASSAYS:
        p = make(m, t, codec, master, True)
        transfer = make(m, t, codec, master, True, True) if t == "M026" else None
        groups = {}
        for g, (sites, peers) in plans[t]["groups"].items():
            is_key = g == plans[t]["oracle"]
            data = checks(p, sites, peers, transfer)
            groups[g] = {
                "hash": blob(out / (t + "." + g + ".safetensors"), data),
                "direct": is_key,
                "statistics": bootstrap(data["signed"], p.key)
                if is_key
                else {"exploratory_means": data["signed"].double().mean(0).tolist()},
            }
        ok = groups[plans[t]["oracle"]]["statistics"]["pass_all"]
        passed[t] = False
        for z in reports[t].values():
            if "group" not in z:
                continue
            z["oracle_replicated"] = ok
            z["status"] = (
                "inconclusive-oracle"
                if not ok
                else "recovered"
                if z["joint"]
                else "search-miss"
            )
            if z["status"] == "recovered":
                passed[t] = True
        put(
            out / (t + ".json"),
            dict(verification=groups, blind=reports[t], replication=ok),
        )
    plot_recovery(out, reports)
    return {
        "recovered": passed,
        "calibrated": passed["M019"] and passed["M020"],
        "methods": reports,
        "checks": 20,
        "resamples": 100000,
    }


def plot_recovery(out, reports):
    """All frozen points, including misses. Exact-address recall and verification differ."""
    pages = [
        '<!doctype html><meta charset="utf-8"><title>Blind recovery</title><style>body{font:16px system-ui;color:#183450;margin:3em}td,th{text-align:left;padding:5px 16px;border-bottom:1px solid #cedce4}svg{background:#f5f8fa}</style><h1>Published Dolma 60M · blind recovery</h1><p>Position shows GPU milliseconds and the fraction of exact addresses nominated. Color identifies the policy. The table separates replication from selection.</p>'
    ]
    colors = {"random": "#254d9c", "activation": "#168363", "attribution": "#b55518"}
    for task, rows in reports.items():
        data = [(k, v) for k, v in rows.items() if "group" in v]
        x = ten([v["gpu_ms"] for k, v in data])
        y = ten([v["nomination"] for k, v in data]).float().mean(1)
        pages.append(
            f'<h2>{task}</h2><svg width="720" height="192"><text x="10" y="20">1</text><text x="10" y="146">0</text><path d="M40 20 V145 H655" stroke="#8196a1" fill="none"/><text x="40" y="178">0 to {float(x.max()):.2f} ms</text>'
        )
        for (k, v), xx, yy in zip(
            data, (40 + 615 * x / x.max()).tolist(), (145 - 125 * y).tolist()
        ):
            color = colors[k.split(".")[0]]
            pages.append(
                f'<circle cx="{xx}" cy="{yy}" r="5" fill="{color}"><title>{k} · {v["status"]}</title></circle>'
            )
        pages.append(
            "</svg><table><tr><th>Policy and k</th><th>GPU ms</th><th>Exact edits</th><th>Ranks</th><th>Nominated</th><th>Verdict</th></tr>"
        )
        for k, v in sorted(rows.items()):
            color = colors[k.split(".")[0]]
            pages.append(
                f'<tr><td style="color:{color}">{k}</td><td>{v.get("gpu_ms", "")}</td><td>{v.get("count", "")}</td><td>{v.get("rank", "")}</td><td>{v.get("nomination", "")}</td><td>{v["status"]}</td></tr>'
            )
        pages.append("</table>")
    with (out / "recovery.html").open("x") as f:
        f.write("".join(pages))
