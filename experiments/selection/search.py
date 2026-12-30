"""Same exact reranker for every policy. No verification keys or held observations."""

import torch

from decoder import writes
from instrumentation import section, finish as collect_times
from manifest import KS, METHODS, ROUTES, require
from runtime import D, blob, finite, gen, idx, ten, tick, timed
from verify_forward import margin


def order(scores, m, route, key, single_layer=False):
    w = m.H if route == "head" else m.U
    size = w if single_layer else m.L * w
    ties = torch.randperm(size, device=D, generator=gen(*key, route, "ties"))
    if scores is not None:
        require(scores.shape == (size,), "universe")
        ties = ties[torch.argsort(scores[ties], stable=True, descending=True)]
    if single_layer:
        return ties
    q = 4 * (ties // w) // m.L
    phase = torch.randperm(4, device=D, generator=gen(*key, "depth"))
    # Unequal quartile sizes (e.g. six-layer Pythia) exhaust without replacement.
    buckets = [ties[q == i] for i in phase]
    size = max(map(len, buckets))
    flat = torch.stack(
        [torch.nn.functional.pad(x, (0, size - len(x)), value=-1) for x in buckets], 1
    ).flatten()
    return flat[flat >= 0]


def activation(z, mode):
    if mode == "core":
        z = z.view(-1, 2, 2, *z.shape[1:])
        d = (z[:, 0] - z[:, 1]).norm(dim=-1)
        val = (d[:, 0] - d[:, 1]).mean(0)
    elif mode == "donor":
        z = z.view(-1, 2, *z.shape[1:])
        val = (z[:, 0] - z[:, 1]).norm(dim=-1).mean(0)
    else:
        z = z.view(-1, 2, *z.shape[1:])
        mag = z.norm(dim=-1)
        val = (mag[:, 0] - mag[:, 1]).mean(0)
    power = z.flatten(0, -3).square().sum(-1).mean(0).sqrt()
    return torch.where(power > 0, val / (power + 1e-12), -torch.inf)


def objective(r, mode):
    if mode == "donor":
        return r.mean(0)
    x = r.reshape(-1, 2, *r.shape[1:])
    return (x[:, 0] - x[:, 1].abs()).mean(0)


class Problem:
    mode = "core"
    routes = ROUTES
    need = 1
    single = False

    def __init__(self, m, task, batch, master):
        self.m = m
        self.task = task
        self.data = batch
        self.key = (master, m.name, task, self.mode)

    def length(self):
        return len(self.data[0])

    def chunks(self, probe=None):
        for start in (
            range(0, self.length(), 32)
            if probe is None
            else [32 * (probe % (self.length() // 32))]
        ):
            yield tuple(v[start : start + 32] for v in self.data)

    def site(self, r, j):
        return (r, *divmod(int(j), self.m.H if r == "head" else self.m.U))

    def run(self, b, sites=(), capture=False, grad=False, identity=False):
        x, mask, c = b
        y, o = self.m(
            x,
            mask,
            {site: float(identity) for site in sites},
            capture=capture,
            grad=grad,
        )
        return margin(y, c), o

    def evaluate(self, sites=(), identity=False, probe=None):
        return torch.cat(
            [self.run(b, sites, identity=identity)[0] for b in self.chunks(probe)]
        )

    def proposal(self, method, probe=None):
        m = self.m
        vals = []
        scores = {r: [] for r in self.routes}
        norms = {r: [] for r in self.routes}
        grad = method == "attribution"
        for b in self.chunks(probe):
            val, o = self.run(b, capture=True, grad=grad)
            vals.append(val.detach())
            nodes = [z for r in self.routes for z in o[r]]
            if grad:
                with section("backward"):
                    grads = iter(torch.autograd.grad(val.sum(), nodes))
            for r in self.routes:
                zs = o[r]
                norms[r].append(
                    torch.cat(
                        [
                            writes(
                                m,
                                r,
                                self.site(r, 0)[1] if self.single else i,
                                z.detach(),
                            )
                            for i, z in enumerate(zs)
                        ],
                        1,
                    )
                )
                if grad:
                    scores[r].append(
                        torch.cat([(z.detach() * next(grads)).sum(-1) for z in zs], 1)
                    )
                elif method == "activation":
                    scores[r].append(torch.cat([z.detach() for z in zs], 1))
        rankings = {}
        dev = {}
        for r in self.routes:
            z = torch.cat(norms[r])
            rms = z.square().mean(0).sqrt()
            s = None
            if method != "random":
                data = torch.cat(scores[r])
                finite(data)
                s = objective(data, self.mode) if grad else activation(data, self.mode)
                require(
                    bool((torch.isfinite(s) | ((s == -torch.inf) & (rms == 0))).all()),
                    "invalid proposal",
                )
            rankings[r] = order(s, m, r, self.key, self.single)
            dev[r + "_order"] = rankings[r]
            dev[r + "_norm"] = rms
            if s is not None:
                dev[r + "_scores"] = s
        clean = torch.cat(vals)
        finite(clean, *[dev[r + "_norm"] for r in self.routes])
        return clean, rankings, dev

    def peers(self, r, j, norm, group=None):
        w = self.m.H if r == "head" else self.m.U
        peers = idx(w) + j // w * w
        peers = peers[peers != j] if group is None else peers[~torch.isin(peers, group)]
        d = (norm[peers].clamp_min(1e-12).log() - norm[j].clamp_min(1e-12).log()).abs()
        p = d.argsort(stable=True)[: max(2, (len(d) + 1) // 2)]
        # No method, rung or held bank in the seed.
        p = p[
            torch.randperm(len(p), device=D, generator=gen(*self.key, r, j, "peer"))[:2]
        ]
        return peers[p], d[p]

    def matched(self, r, group, norm):
        used = []
        for j in group.tolist():
            if len(group) == 1:
                yield self.peers(r, j, norm)
                continue
            w = self.m.H if r == "head" else self.m.U
            pool = idx(w) + j // w * w
            pool = pool[~torch.isin(pool, group)]
            delta = (
                norm[pool].clamp_min(1e-12).log() - norm[j].clamp_min(1e-12).log()
            ).abs()
            near = delta.argsort(stable=True)[: max(2, (len(pool) + 1) // 2)]
            choices = near[
                torch.randperm(
                    len(near), device=D, generator=gen(*self.key, r, j, "peer")
                )
            ]
            if used:
                choices = choices[~torch.isin(pool[choices], torch.cat(used))]
            require(len(choices) >= 2, "collision-free pairs")
            z = choices[:2]
            used.append(pool[z])
            yield pool[z], delta[z]

    def exact(self, clean, r, j, probe=None):
        with section("exact." + r):
            z = self.evaluate([self.site(r, j)], probe=probe)
        return objective(clean - z, self.mode)

    def finish(self, clean, rank, dev, values, probe=None):
        record = {}
        for r, v in values.items():
            finite(v)
            chosen = rank[r][v.argsort(descending=True, stable=True)[: self.need]]
            peers = []
            distance = []
            prior = []
            for p, d in self.matched(r, chosen, dev[r + "_norm"]):
                peers.append(p.tolist())
                distance.append(d.tolist())
                prior.append(torch.isin(p, rank[r][: len(v)]).tolist())
            # For the paired control, match two entire pairs.
            effects = []
            for group in zip(*peers):
                effects.append(
                    objective(
                        clean
                        - self.evaluate([self.site(r, j) for j in group], probe=probe),
                        self.mode,
                    )
                )
            if self.need > 1:
                dev[r + "_joint"] = objective(
                    clean
                    - self.evaluate(
                        [self.site(r, j) for j in chosen.tolist()], probe=probe
                    ),
                    self.mode,
                ).view(1)
            with section("restore." + r):
                restored = self.evaluate(probe=probe)
            require(bool(((restored - clean).abs() <= 1e-4).all()), "restoration")
            dev[r + "_exact"] = v
            dev[r + "_peer_effects"] = torch.stack(effects)
            record[r] = dict(
                count=len(v),
                total=len(rank[r]),
                nominee=chosen.tolist(),
                peers=peers,
                distances=distance,
                prior=prior,
            )
        return record


def trial(p, method, counts, probe=None):
    clean, rank, dev = p.proposal(method, probe)
    sites = [p.site(r, int(rank[r][0])) for r in p.routes]
    sham = p.evaluate(sites, identity=True, probe=probe)
    require(bool(((clean - sham).abs() <= 1e-4).all()), "identity")
    values = {
        r: torch.stack(
            [p.exact(clean, r, j, probe) for j in rank[r][: counts[r]].tolist()]
        )
        for r in p.routes
    }
    record = p.finish(clean, rank, dev, values, probe)
    return record, dev


def shuffle(items, *key):
    return [
        items[i]
        for i in torch.randperm(len(items), generator=gen(*key), device=D).tolist()
    ]


def sample(p, op):
    if op in METHODS:
        return p.proposal(op)
    sites = [p.site(r, 0) for r in p.routes]
    if op == "identity":
        return p.evaluate(sites, True)
    if op in p.routes:
        return p.exact(p._clean, op, 0)
    if op == "selection":
        return p.finish(
            p._clean, p._rank, dict(p._dev), {r: idx(8).float() for r in p.routes}
        )
    raise ValueError(op)


def tariff(p, second=None):
    # Time the entire operation, including one global reduction/sort. For core
    # cells, concatenate the independently sampled 64-draw banks at batch 32.
    ops = [*METHODS, "identity", "selection", *p.routes]
    samples = {op: [] for op in ops}
    if second is not None:
        require(
            p.mode == second.mode == "core" and p.length() == second.length() == 256,
            "pilot exposure",
        )
        merged = tuple(
            torch.cat([x, z]) for x, z in zip(p.data, second.data, strict=True)
        )
        measured = Problem(p.m, p.task, merged, p.key[0])
    else:
        measured = p
    measured._clean, measured._rank, measured._dev = measured.proposal("random")
    from adaptive import measure

    return measure(p, measured, ops, samples)


def allocate(p, pricing, a, k):
    rates = ten(
        [pricing["tariff"][i] for i in (*METHODS, "identity", "selection", *p.routes)],
        dtype=torch.float64,
    )
    finite(rates)
    require(bool((rates > 0).all()), "tariff")
    fixed = rates[3:5].sum()
    edit = rates[5:]
    cap = fixed + rates[0] + k * edit.sum()
    left = cap - fixed - rates[METHODS.index(a)]
    # The reference protocol is exactly k per route even if edit rates differ.
    counts = (
        torch.full_like(edit, k)
        if a == "random"
        else (left / len(edit) / edit).floor().clamp_min(0)
    )
    sizes = ten(
        [
            (1 if p.single else p.m.L) * (p.m.H if r == "head" else p.m.U)
            for r in p.routes
        ]
    )
    counts = counts.minimum(sizes).long()
    cost = fixed + rates[METHODS.index(a)] + (edit * counts).sum()
    return dict(
        cap=float(cap),
        charged=float(cost),
        slack=float(cap - cost),
        counts=dict(zip(p.routes, counts.tolist())),
        feasible=bool((counts >= p.need).all()),
    )


def schedule(p, pricing, ks):
    return {f"{a}.{k}": allocate(p, pricing, a, k) for a in METHODS for k in ks}


def search(p, pricing, plan, root, ks=KS):
    entries = {}
    for a, k in shuffle([(a, k) for k in ks for a in METHODS], *p.key, "order"):
        tick()
        key = f"{a}.{k}"
        q = plan[key]
        item = dict(budget=q, matched=False, status="infeasible")
        entries[key] = item
        if not q["feasible"]:
            continue
        torch.cuda.reset_peak_memory_stats()
        (rec, dev), elapsed = timed(lambda a=a, q=q: trial(p, a, q["counts"]))
        if p.mode != "core":
            from freeze import obscure

            for route in p.routes:
                obscure(p, route, dev, rec[route])
        item.update(
            status="observed",
            nested_ms=collect_times(),
            selection=rec,
            actual_ms=elapsed[0],
            wall_ms=elapsed[1],
            physical_ms=elapsed[0],
            shared=False,
            peak=torch.cuda.max_memory_allocated(),
            backwards=p.length() // 32 if a == "attribution" else 0,
            exposure=p.length(),
            evidence=blob(root / (key + ".safetensors"), dev),
        )
    for k in ks:
        rows = [entries[f"{a}.{k}"] for a in METHODS]
        measured = [r for r in rows if r["status"] == "observed"]
        if measured:
            t = ten([r["actual_ms"] for r in measured], dtype=torch.float64)
            for r in measured:
                r["overrun"] = r["actual_ms"] > 1.05 * r["budget"]["cap"]
                r["matched"] = (
                    pricing["stable"]
                    and len(measured) == 3
                    and not r["overrun"]
                    and bool(t.max() <= 1.05 * t.min())
                    and bool(t.max() <= 1.05 * r["budget"]["cap"])
                )
    return entries
