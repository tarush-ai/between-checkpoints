"""Intervene only on the final start MLP input or the scalar product."""


class Trial:
    def count(self, name, full=False):
        key = "full" if full else "suffix"
        assert self.counts[key] < (3 if full else 256)
        self.counts[key] += 1
        with open("attempts", "ab", buffering=0) as f:
            f.write(f"{self.k} {key} {self.counts[key]} {name}\n".encode())
            os.fdatasync(f.fileno())
        assert not Path("stop").exists()

    def suffix(self, name, h, n=None):
        self.count(name)
        w = self.w
        if n is None:
            up, gate = nn.linear(
                rms(h) * w["blocks.15.ff_norm.weight"], w["blocks.15.ff_proj.weight"]
            ).chunk(2, -1)
            n = nn.silu(gate) * up
        y = h + nn.linear(n, w["blocks.15.ff_out.weight"])
        return n, y, readout(w, y)

    def parity(self, whole, short):
        n, y, log = short
        gaps = (log - whole["logits"][:, 0]).double()
        peak = gaps.abs().max()
        floor = gaps.square().mean(1).sqrt().max()
        err = (whole["n"][:, U] - n[:, U]).abs()
        assert (
            peak < 0.002
            and floor < 0.0002
            and (err < 3e-5 * (1 + whole["n"][:, U].abs())).all()
        ), "suffix parity"
        return t.stack(
            [
                peak,
                floor,
                err.max(),
                (n - whole["n"]).abs().max(),
                (y - whole["y"]).abs().max(),
            ]
        )

    def __init__(self, k, hosts, block):
        self.k = k
        self.w = {
            n.removeprefix("model/transformer."): v
            for n, v in matrices(k).items()
            if n.startswith("model/")
        }
        assert len(self.w) == 99
        self.target = hosts[:, 1]
        self.rows = {}
        self.bounds = []
        self.counts = dict(suffix=0, full=0)
        self.restores = 0
        if req["mode"] == "extend":
            p = loadpart("base" + str(k))
            for n, v in assign(hosts).items():
                assert t.equal(p[n], v)
            assert p["schedule"][0] == k
            self.counts.update(
                full=3,
                suffix=req["used"][str(k)] if req["matched"] else int(p["spent"]),
            )
            self.p = p
            self.zero = self.suffix("reuse", p["h"])
            assert t.equal(p["n"], self.zero[0]) and t.equal(p["y"], self.zero[1])
        else:
            p = assign(hosts)
            self.count("baseline", True)
            whole = panel(self.w, hosts, block)
            p.update({n: v for n, v in whole.items() if n != "logits"})
            self.p = p
            info = geometry(self.w, p, hosts, k)
            h = p["h"]
            extreme = (p["x"] + scale(p["e"] - 0.656 * p["f"], 0.5 * p["sd"])).float()
            self.count("restore", True)
            restored = panel(self.w, hosts, block, (h, extreme, True))
            assert all(t.equal(whole[n], restored[n]) for n in whole), (
                "whole restoration"
            )
            del restored
            self.zero = self.suffix("untouched", h)
            gap = self.parity(whole, self.zero)
            # Prefer the same kernel in both arms. Do not substitute a noisy cross-kernel clamp.
            self.count("extreme", True)
            changed = panel(self.w, hosts, block, (h, extreme, False))
            assert t.equal(changed["h"], extreme) and t.equal(
                changed["b14"], whole["b14"]
            )
            assert t.equal(changed["logits"][:, 1:], whole["logits"][:, 1:]), (
                "later logit"
            )
            assert not t.equal(changed["logits"][:, 0], whole["logits"][:, 0])
            extreme_out = self.suffix("extreme", extreme)
            gap2 = self.parity(changed, extreme_out)
            del whole, changed, extreme_out
            for label0, inp in [
                ("zero", (p["x"] + p["sd"][:, None] * 0 * p["e"]).float()),
                ("self", h[ar(128)]),
                ("same", h[p["reps"][p["types"]]]),
            ]:
                z = self.suffix(label0, inp)
                assert all(t.equal(a, b) for a, b in zip(z, self.zero))
            assert t.equal(self.zero[2], self.zero[2][p["reps"][p["types"]]])
            assert (self.zero[0][:, U].double() - p["s"]).abs().max() <= gap[2] + 1e-10
            p["n"], p["y"] = self.zero[:2]
            p["s"] = p["n"][:, U].double()
            p["baselineError"] = bounded(
                p["L"] * p["s"], p["z"], p["x"], p["R"], p["L"]
            )
            p["mu"] = design(p, p["x"], p["e"], p["s"])["mu"]
            p["parity"] = t.stack([gap, gap2])
            truth = nn.cross_entropy(self.zero[2], self.target, reduction="none")
            self.info = dict(
                **info,
                parity=p["parity"],
                later=0,
                restore=0,
                startLoss=truth.double().mean(),
                counts=self.counts.copy(),
            )
            publish(
                "check" + str(k),
                dict(parity=p["parity"], leverage=p["leverage"], loss=truth),
                self.info,
            )
        self.clean = nn.log_softmax(self.zero[2].double(), dim=1)
        self.host = ar(128)
        self.equal = self.p["groups"][self.p["types"]]
        self.standard = self.score(self.zero[2], None)
        assert (
            self.standard["loss"]
            - nn.cross_entropy(self.zero[2], self.target, reduction="none").double()
        ).abs().max() < 1e-5

    def score(self, log, owner):
        forward = owner is None
        src = self.host if forward else owner
        lp = nn.log_softmax(log.double(), dim=1)
        ref = self.clean[src]
        if forward:
            target = log[self.host, self.target]
            rank = (log > target[:, None]).sum(1).double() + 1
            loss = -lp[self.host, self.target]
        else:
            # All observed successor labels belonging to each reverse recipient.
            mask = self.equal[src]
            ordered = log.sort(1).values
            rank = dot(
                mask,
                (
                    log.size(1)
                    + 1
                    - t.searchsorted(
                        ordered, log[:, self.target].contiguous(), right=True
                    )
                ).double(),
            )
            loss = -dot(mask, lp[:, self.target])
        return dict(
            loss=loss,
            rank=rank,
            entropy=-dot(lp.exp(), lp),
            kl=dot(ref.exp(), ref - lp),
            move=(log.double() - self.zero[2][src].double()).square().mean(1).sqrt(),
            flip=(log.argmax(1) != self.zero[2][src].argmax(1)).double(),
        )

    def arm(self, name, x, dose, owner=None, reuse=None, restore=False):
        p = self.p
        src = self.host if owner is None else owner
        assert name not in self.rows and x.shape == (128, 384)
        h = x.float()
        free = self.suffix(name, h) if reuse is None else reuse
        n, y, log = free
        z = n.clone()
        z[:, U] = p["n"][src, U]
        clamp = self.suffix(name + "Clamp", h, z)
        recovered = z.clone()
        recovered[:, U] = n[:, U]
        assert t.equal(recovered, n)
        if restore:
            back = self.suffix(name + "Restore", h, recovered)
            assert all(t.equal(a, b) for a, b in zip(back, free))
            self.restores += 1
        base = self.standard if owner is None else self.score(self.zero[2][src], src)
        b = self.score(log, owner)
        c = self.score(clamp[2], owner)
        delta = n[:, U].double() - p["s"][src]
        d = scale(p["writer"], delta)
        error = norm(y.double() - clamp[1].double() - d)
        assert (
            error < 3e-5 * (1 + norm(y.double()) + norm(d) + norm(clamp[1].double()))
        ).all(), "full down"
        ref = p["x"][src]
        actual = h.double()
        dx = actual - ref
        dy = y.double() - p["y"][src].double()
        L, R, e, f = p["L"], p["R"], p["e"], p["f"]
        truth = scalar(actual, R, L)
        err = bounded(n[:, U].double() * L, truth, actual, R, L)
        self.bounds.append(t.stack([err.max(), error.max()]))
        eps = err + p["baselineError"][src] + 1e-11
        close(d @ e, delta * L)
        close(d @ f, delta * L * p["ratio"])
        dr = radius(actual) - radius(ref)
        readers = reader(actual, R) - reader(ref, R)
        self.rows[name] = dict(
            dose=dose,
            da=dx @ e,
            df=dx @ f,
            norm=norm(dx),
            nnRatio=norm(dx) / p["nn"][src],
            dr=dr,
            up=readers[:, 0],
            gate=readers[:, 1],
            raw=norm(dx @ R.T),
            z=delta * L,
            truth=truth - p["z"][src],
            eps=eps,
            pred=dot(dx, p["grad"][src]),
            viaUp=dot(dx, p["gradUp"][src]),
            focusF=(dx + d) @ f,
            focusE=(dx + d) @ e,
            outE=dy @ e,
            outF=dy @ f,
            energyE=norm(dy[:, trio]).square(),
            energyOther=norm(dy[:, ~trio]).square(),
            clampE=(clamp[1].double() - p["y"][src].double()) @ e,
            clampF=(clamp[1].double() - p["y"][src].double()) @ f,
            rest=norm(dy - dx - d),
            cost=b["loss"] - base["loss"],
            gain=c["loss"] - b["loss"],
            rankGain=c["rank"] - b["rank"],
            klGain=c["kl"] - b["kl"],
            **b,
            **{"clamp" + k: v for k, v in c.items()},
        )
        return free

    def baseline_edits(self):
        p = self.p
        s = p["s"]
        after = p["y"].double() @ p["e"]
        star = s - after / p["L"]
        for name, val in dict(
            mean=p["mu"],
            donor=s[p["near"]],
            zero=t.zeros_like(s),
            erase=star,
            opposite=2 * s - star,
        ).items():
            z = p["n"].clone()
            z[:, U] = val.float()
            _, y, log = self.suffix(name, p["h"], z)
            z[:, U] = p["n"][:, U]
            assert t.equal(z, p["n"])
            if name == "erase":
                assert (
                    norm(y.double()) * 3e-5 + 1e-5 > (y.double() @ p["e"]).abs()
                ).all()
                check = self.suffix("cleanRestore", p["h"], z)
                assert all(t.equal(a, b) for a, b in zip(check, self.zero))
                self.restores += 1
            b = self.score(log, None)
            gain = b["loss"] - self.standard["loss"]
            self.rows[name] = dict(
                gain=gain,
                cost=gain,
                rankGain=b["rank"] - self.standard["rank"],
                klGain=b["kl"],
                excursion=(val - s) / p["sdProd"],
                shift=val - s,
                outE=y.double() @ p["e"],
                outF=y.double() @ p["f"],
                **b,
            )

    def swaps(self, pilot):
        p = self.p
        x, e, a = p["x"], p["e"], p["a"]
        for kind in ["near", "random"]:
            j = p[kind]
            da = a[j] - a
            fore = scale(e, da)
            back = x[j] - x - fore
            if pilot:
                r = self.arm(kind + "10", x + fore, da)
                q = self.arm(kind + "01", x + back, da)
                donor = self.arm(kind + "11", x[j], da, restore=True)
                assert all(t.equal(u, v[j]) for u, v in zip(donor, self.zero)), (
                    "donor reconstruction"
                )
                self.arm(kind + "R10", x + back, -da, j, q)
                self.arm(kind + "R01", x + fore, -da, j, r)
                self.arm(kind + "R11", x, -da, j, self.zero)
            else:
                v = back * small
                # 10 is shared across ambient and restricted swaps, including the reverse context.
                for m, src, h, step, own in [
                    ("S", x, v, fore, None),
                    ("T", x[j], -v, -fore, j),
                ]:
                    self.arm(kind + m + "01", src + h, da if own is None else -da, own)
                    self.arm(
                        kind + m + "11", src + h + step, da if own is None else -da, own
                    )

    def transport(self, pilot):
        p = self.p
        for kind in ["jn", "jr"]:
            d = p["x"][p[kind]] - p["x"][p["i"]]
            a = d @ p["e"]
            s = t.where(a < 0, -1.0, 1.0).double()
            d = scale(d, s)
            u = scale(p["e"], a.abs())
            for q in [8] if pilot else [2, 1]:
                for tag, inc in [("F", u), ("B", d - u), ("J", d)]:
                    self.arm(
                        kind + tag + str(q),
                        p["x"] + inc / q,
                        a.abs() / q,
                        restore=pilot and tag == "J",
                    )

    def natural(self, pilot):
        p = self.p
        x, e, f, v = p["x"], p["e"], p["f"], p["v"]
        for tag, d in dict(e=e, f=f, v=v, joint=e + v).items():
            for q in [128, 32, 2] if pilot else [8]:
                for s in [-1, 1]:
                    self.arm(
                        label(tag, q, s),
                        x + scale(d, s * p["sd"] / q),
                        s * p["sd"] / q,
                        restore=q == 128,
                    )
        self.transport(pilot)
        self.swaps(pilot)

    def other(self):
        p = self.p
        x, e, f, v = p["x"], p["e"], p["f"], p["v"]
        vf = scale(f, v @ f)
        directions = {
            "v377": v * small,
            "along": vf,
            "across": v - vf,
            "shuf": p["shuffle"],
            "equal": unit(e + v),
            "half": e + 0.5 * v,
        }
        for name, lam in [
            ("neg", -0.656),
            ("flat", 0.335),
            ("parallel", 0.410),
            ("cancel", 0.656),
            ("one", 1.0),
        ]:
            directions[name] = e + lam * f
        for tag, d in directions.items():
            for q in (
                [128, 2]
                if tag in ("neg", "flat", "parallel", "cancel", "one", "half")
                else [2]
            ):
                for s in [-1, 1]:
                    self.arm(
                        label(tag, q, s), x + scale(d, s * p["sd"] / q), s * p["sd"] / q
                    )

        # Fixed RMS controls. Random training background rotated to the same angle.
        def tangent(z, x):
            return unit(z - scale(unit(x), dot(unit(x), z)))

        step = p["sd"] / 2
        u = unit(x)
        theta = 2 * (step / (2 * norm(x))).clamp_max(1).asin()
        assert (step < 2 * norm(x)).all()
        for tag, z in [("sphere", e + v), ("angle", p["shuffle"])]:
            for s in [-1, 1]:
                inp = scale(x, theta.cos()) + scale(
                    tangent(z, x), norm(x) * s * theta.sin()
                )
                close(norm(inp), norm(x))
                close(norm(inp - x), step)
                self.arm(label(tag, 2, s), inp, s * step)
        # Restrict a Householder reflection to the complement of the two readers in 377.
        r = p["R"] * small
        Q = t.linalg.qr(r.T, mode="reduced").Q
        old = x * small
        remainder = old - (old @ Q) @ Q.T
        direction = unit(remainder - remainder[p["random"]])
        delta = scale(direction, -2 * dot(remainder, direction))
        close(norm(x + delta), norm(x))
        close((x + delta) @ p["R"].T, x @ p["R"].T)
        # Same chord length within the 377-sphere, now rotating toward the gate.
        angle = 2 * (norm(delta) / (2 * norm(old))).clamp_max(1).asin()
        matched = scale(old, angle.cos() - 1) + scale(
            tangent(r[1], old), angle.sin() * norm(old)
        )
        close(norm(delta), norm(matched))
        for name, d in [
            ("reflect", delta),
            ("gateTurn", matched),
            ("inflate", 0.125 * remainder),
            ("shrink", -0.125 * remainder),
        ]:
            self.arm(name, x + d, norm(d), restore=name == "reflect")
            if name == "reflect":
                row = self.rows[name]
                assert (
                    row["z"].abs() <= row["eps"] + 1e-6 * (1 + p["z"].abs())
                ).all(), "preserving control"
        self.baseline_edits()

    def report(self, part):
        p = self.p
        ms = getms(p)
        groups = p["groups"]
        pilot = part == "core"
        r = self.rows
        names = (
            ["e", "f", "v", "joint"]
            if pilot
            else [
                "flat",
                "parallel",
                "neg",
                "cancel",
                "half",
                "v377",
                "along",
                "across",
                "shuf",
                "equal",
                "sphere",
                "angle",
            ]
        )
        key = (
            ["near10", "near01", "near11", "random11", "jrJ8", "jnJ8"]
            if pilot
            else [
                "nearS11",
                "randomS11",
                "jrJ1",
                "jnJ1",
                "reflect",
                "gateTurn",
                "shrink",
                "inflate",
            ]
        )
        effects = {n: brief(r[n], groups, ms) for n in key}
        curves = {}
        gains = {}
        for tag in names:
            for q in [128, 32, 2] if pilot else [2]:
                a, b = [r[label(tag, q, s)] for s in [1, -1]]
                curves[tag + str(q)] = curve(a, b, ms)
                gains[tag + str(q)] = detail(
                    combine(groups, (a["gain"] + b["gain"]) / 2)
                )
                if q == 128:
                    # Symmetric differences against actual FP64 edits, with the two observed rounding errors.
                    observed = (a["z"] - b["z"]) - (a["truth"] - b["truth"])
                    assert (observed.abs() < a["eps"] + b["eps"] + 1e-9).all()
        if not pilot:
            for name in ["mean", "donor", "zero", "erase", "opposite"]:
                effects[name] = summary_effect(r[name], groups)
        high = t.stack(self.bounds).amax(0)
        base = dict(
            W=self.k,
            counts=self.counts.copy(),
            restores=self.restores,
            maxerr=high,
            curves=curves,
            gains=gains,
            effects=effects,
        )
        if pilot:
            p["spent"] = T(self.counts["suffix"], I)
            publish(
                "base" + str(self.k),
                p,
                dict(
                    W=self.k,
                    counts=self.counts.copy(),
                    slopes=curves["joint2"],
                    effects=gains["joint2"],
                ),
            )
        publish(
            part + str(self.k),
            {n + "__" + k: v for n, row in r.items() for k, v in row.items()},
            base,
        )
        self.rows = {}
        self.bounds = []
        self.restores = 0


def main():
    hosts, block = original_panel()
    for k, _ in req["segments"]:
        if "snap" + str(k) not in inputs:
            publish("missing" + str(k), dict(W=T(k, I)), dict(W=k, available=False))
            continue
        trial = Trial(k, hosts, block)
        if req["mode"] != "extend":
            trial.natural(True)
            trial.report("core")
        if req["mode"] != "pilot":
            trial.natural(False)
            trial.other()
            trial.report("extra")
        del trial
