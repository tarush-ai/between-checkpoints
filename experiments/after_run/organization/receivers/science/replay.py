"""Only unchanged native trajectories. Interventions in separate tensors after both anchors."""


def audit_batch(tr, batch0, advance):
    import native

    class Sink:
        def take(self, *args):
            pass

    tap = native.Taps(
        tr, batch0["instance_mask"][:, None] & (ar(2048) < 2047), Sink(), lambda _: None
    )
    try:
        tap.arm()
        loss = advance()
    finally:
        tap.close()
    assert tap.stages == ["clip", "step"]
    f, part = inputs["observation"]
    buf = bytearray(os.pread(f, part["size"], 0))
    assert sha(buf) == part["sha256"]
    raw0 = t.frombuffer(buf, dtype=t.uint8).cuda()

    def get(n, dtype):
        spec = wire["update"][n]
        return (
            raw0[spec["offset"] : spec["offset"] + spec["bytes"]]
            .view(dtype)
            .reshape(spec["shape"])
        )

    assert t.equal(get("M", t.uint8).bool(), tap.mask)
    assert t.equal(get("CE", t.float32), cat(tap.ce))
    telem = get("T512", t.uint8).flatten()[:256].view(F)
    assert t.equal(
        telem[:7],
        stack(
            [
                v.double().reshape(())
                for v in [*tap.sums, *tap.div, T(1), tap.norm, tap.c]
            ]
        ),
    )
    group = tr.optim.param_groups[0]
    assert (group["weight_decay"], *group["betas"], group["eps"], group["lr"]) == (
        0.05,
        0.9,
        0.95,
        1e-8,
        tap.eta,
    )
    params = list(tr.model.named_parameters())
    assert len(params) == 99
    assert all(t.equal(g * tap.c, q) for g, q in zip(tap.g, tap.q))
    return loss, dict(
        grad={n.removeprefix("transformer."): v for (n, _), v in zip(params, tap.g)},
        clip=tap.c,
        lr=tap.eta,
        ce=cat(tap.ce),
        half=tap.g1,
    )


def scratch_damage(w, row, arm):
    token = short["ids"][row : row + 1]
    b, j, q = [(1, 1430, 31), (1, 396, 31), (1, 1430, 0), (1, 809, 31), (7, 439, 31)][
        arm
    ]
    assert allowed[b, j]
    y = w["wte.weight"][token]
    for i in range(b + 1):
        y, p, *_ = block(w, i, y, record=True)
    alt = y.clone()
    alt[:, q:] -= p[:, q:, j, None] * w[keys(b)[1]][:, j]
    pair = tail(w, b, cat([y, alt]))[:, 31]
    loss = ce(project(w, pair.double()), nlabel[row].expand(2))
    return loss[1] - loss[0]


class SliceMismatch(Exception):
    pass


def row_gradient(tr, batch0, index, obs):
    # Stop inside the exact fused-loss call. Never mutate parameter .grad or optimizer state.
    loss = tr.loss_fn
    cell = dict(zip(loss.__code__.co_freevars, loss.__closure__))["cross_entropy_loss"]
    original = cell.cell_contents
    start = 0
    assert (index < 48).all()
    result = {}

    class Done(Exception):
        pass

    def capture(*args, **kwargs):
        v = original(*args, **kwargs)[0].view(48, 2047)
        if not t.equal(v, obs["ce"][start : start + 48]):
            raise SliceMismatch
        params = list(tr.model.named_parameters())
        seed = t.zeros_like(v)
        seed[index - start] = 1.0 / 196608
        with t.autocast(device_type="cuda", enabled=False):
            gradients = t.autograd.grad(
                v,
                [p for n, p in params],
                grad_outputs=seed.contiguous(),
                retain_graph=True,
            )
            # Check that the row plus its complement recovers the native half-batch.
            rest = t.autograd.grad(
                v,
                [p for n, p in params],
                grad_outputs=(1.0 / 196608 - seed).contiguous(),
            )
            err = []
            size = []
            for (n, _), a, b, first in zip(params, gradients, rest, obs["half"]):
                ref = (
                    first
                    if not start
                    else obs["grad"][n.removeprefix("transformer.")] - first
                )
                err.append((a.double() + b.double() - ref).square().sum())
                size.append(ref.double().square().sum())
            relative = stack(err).sum().sqrt() / stack(size).sum().sqrt().clamp_min(
                1e-14
            )
            if not relative < 0.03:
                raise SliceMismatch
        result.update(
            {
                n.removeprefix("transformer."): g.detach()
                for (n, p), g in zip(params, gradients)
            }
        )
        raise Done

    cell.cell_contents = capture
    try:
        with t.enable_grad(), t.autocast(device_type="cuda", dtype=t.bfloat16):
            tr.train_micro_batch(
                {n: x[start : start + 48] for n, x in batch0.items()}, 196608
            )
    except Done:
        pass
    finally:
        cell.cell_contents = original
    assert len(result) == 99
    return result


def scratch(k, root, actual, obs, groups, case):
    w = model(root)
    assert abs(rates[k] - obs["lr"]) < 1e-10
    host, arm = 0, 4

    def adjust(row=None, carry=False, fixed=False):
        g = {a: (u if row is None else u - row[a]) for a, u in obs["grad"].items()}
        clip = (
            1
            / (
                stack([x.double().square().sum() for x in g.values()]).sum().sqrt()
                + 1e-6
            )
        ).clamp_max(1.0)
        if fixed or row is None:
            clip = obs["clip"]
        if carry:
            clip = T(0)
        out = {}
        for a, x in w.items():
            m, v = [root[name + "/transformer." + a] for name in ["m1", "m2"]]
            out[a] = candidate_step(k, x, m, v, g[a] * clip).float()
        return out

    full = adjust()
    error = stack([(full[a] - actual[a]).abs().max() for a in full]).max()
    assert error <= 2e-6

    def measure(w):
        return scratch_damage(w, host, arm)

    pre = measure(w)
    value = measure(actual)
    noop = measure(full)
    carry = measure(adjust(carry=True))
    rows0 = stack(
        [
            stack([measure(adjust(group, fixed=fixed)) for fixed in [False, True]])
            for group in groups
        ]
    )
    costs = value - rows0
    noise = t.maximum((value - noop).abs(), (pre - case["baseline"]).abs())
    report(
        "remove" + str(k),
        dict(candidate=case["groups"], arms=rows0, cost=costs),
        "credit",
        "nested groups removed after paired parity",
        [3, 4, 5],
        W=k,
        stratum=mode,
        actual=value - pre,
        sizes=[2, 4, 8],
        loo=8,
        carry=carry - pre,
        replayGap=noise,
        removal=costs,
        margin=summary_delta(costs, noise),
        weightError=error,
    )


def upstream_frame(w, old=None):
    # Focal types only. Store full prefixes in GPU memory for one update, then discard.
    case = loadpart("trajectory")["case"][reps]
    assert case.sum() == 3
    seq = hosts[reps[case], :1]
    answer = hosts[reps[case], 1]
    y = w["wte.weight"][seq]
    clean = []
    responses = []
    # 0 = live, 1 = old embedding, 2..16 = old whole-block response in one upstream layer.
    for layer in range(15):
        clean.append(y)
        y = block(w, layer, y)
        responses.append(y - clean[-1])
    _, _, h, *_ = block(w, 15, y, record=True)
    now = dict(
        start=clean[0].clone(),
        deltas=stack(responses),
        incoming=h[:, 0].clone(),
        final={n: w[n].clone() for n in (*keys(15), "ln_f.weight", "ff_out.weight")},
    )
    if old is None:
        return now, None
    branch = clean[0].expand(17, -1, -1, -1).clone()
    branch[1] = old["start"]
    for layer in range(15):
        forward = block(w, layer, branch.flatten(0, 1)).view_as(branch)
        forward[2 + layer] = branch[2 + layer] + old["deltas"][layer]
        branch = forward
    _, _, newH, *_ = block(w, 15, branch.flatten(0, 1), record=True)
    hidden = newH[:, 0].double()
    j = T([U], I)
    det = features(w, hidden, 15, j)[0]["det"].view(17, 3)
    # At the last MLP we can independently switch incoming state, local MLP weights,
    # RMS input gain, and readout. The local treatment includes other B15 writers.
    xa, xd, xr = keys(15)
    rows0 = []
    for state, local, gain, suffix in itertools.product(range(2), repeat=4):
        eq = dict(old["final"])
        if local:
            eq[xa] = w[xa]
            eq[xd] = w[xd]
        if gain:
            eq[xr] = w[xr]
        if suffix:
            eq["ln_f.weight"] = w["ln_f.weight"]
            eq["ff_out.weight"] = w["ff_out.weight"]
        x = [old["incoming"], now["incoming"]][state].double()
        value = features(eq, x, 15, j)[0]
        z = tensor_map(eq, 15, x)
        off = z - value["base"] * eq[xd][:, U]
        delta = ce(project(eq, off), answer) - ce(project(eq, z), answer)
        rows0.append(join2(value["det"][:, 0], delta))
    grid = stack(rows0)
    assert (det[0] - grid[-1, :, 0]).abs().max() < 1e-4
    return now, (det, grid)


def unchanged(k, stop, root, end, metadata, records):
    import argparse

    sys.path.insert(0, str(Path.cwd()))
    from probe import ladder, Trainer, IterableDataset, deterministic
    from olmo.optim import CosWithWarmup
    from check02 import verify, check, batch, digest, raw as cuda_bytes
    from joint02 import resume
    import device

    device.runtime()
    deterministic.configure()
    rates = cuda_bytes(Path("lr-f64le.bin").read_bytes()).view(F)
    oldlr = CosWithWarmup.get_lr
    CosWithWarmup.get_lr = (
        lambda self, initial_lr, step, max_steps: rates[step - 1].item()
        if step
        else oldlr(self, initial_lr, step, max_steps)
    )
    IterableDataset._build_and_save_global_indices = lambda self: None
    ladder.find_latest_checkpoint = lambda *_: None
    config = ladder.config_from_args

    def settings(args):
        c = config(args)
        c.save_folder = str(Path("training").resolve())
        c.remote_save_folder = None
        c.evaluators = []
        c.stop_at = 28820
        c.data.num_workers = 0
        c.data.paths = [str(Path("tokens.bin").absolute())]
        return c

    ladder.config_from_args = settings
    old = Trainer.load_trainer_state_dict

    def local_state(tr, sd):
        state = dict(sd)
        for name in list(state):
            if "checkpoints" in name:
                state[name] = []
        return old(tr, state)

    Trainer.load_trainer_state_dict = local_state
    finished = []

    def fit(tr):
        deterministic.attach(tr, strict=True)
        assert tr.global_step == 5000 and tr.max_steps == 29032
        verify(tr, records["5000"])

        # Constructor disables efficient SDPA globally. Detect and reverse it ONLY in evaluation.
        def ensure_training():
            assert (
                t.are_deterministic_algorithms_enabled()
                and not t.is_deterministic_algorithms_warn_only_enabled()
            )
            assert (
                t.backends.cuda.flash_sdp_enabled()
                and t.backends.cuda.math_sdp_enabled()
            )
            assert not t.backends.cuda.mem_efficient_sdp_enabled()
            assert not t.backends.cuda.matmul.allow_tf32 and not t.is_autocast_enabled()

        def evaluation():
            return t.backends.cuda.sdp_kernel(
                enable_flash=True, enable_math=True, enable_mem_efficient=True
            )

        ensure_training()
        rows0 = []
        before = None
        sd = None

        previousFrame = None
        shifts = []
        grid = []

        def snapshot():
            nonlocal before, sd, previousFrame
            with t.no_grad(), evaluation():
                item, before = movie_row(weights(tr), before, sd)
                sd = item["sd"]
                rows0.append(item)
                previousFrame, panel = upstream_frame(weights(tr), previousFrame)
                if panel is not None:
                    shifts.append(panel[0])
                    grid.append(panel[1])
            ensure_training()

        after = None
        for instrument in (False, True):
            resume(tr, root, metadata)
            assert tr.global_step == k and len(weights(tr)) == 99
            verify(tr, records[str(k)])
            tr.model.train()
            if instrument and mode == "formation":
                snapshot()
            for update in range(k + 1, stop + 1):
                tick("before update")
                assert not Path("stop").exists()
                index = update - k + int(instrument) * (stop - k)
                with open("attempts", "ab", buffering=0) as ledger:
                    ledger.write(f"{k} replay {index} U{update}\n".encode())
                    os.fdatasync(ledger.fileno())
                row = records[str(update)]
                b = batch(update)
                check(
                    update,
                    dict(input=digest(b["input_ids"]), mask=digest(b["instance_mask"])),
                    row,
                )
                tr.global_step += 1
                tr.global_train_examples_seen_this_epoch += 96
                tr.global_train_tokens_seen += 196608

                def advance():
                    return tr.train_step(
                        b, reduce_global_loss=tr.should_log_this_step()
                    )["train/CrossEntropyLoss"]

                if update == k + 1 and instrument:
                    loss, obs = audit_batch(tr, b, advance)
                else:
                    loss = advance()
                verify(tr, row, b, loss)
                if update in req["dates"] and update != stop:
                    anchor = matrices(update)
                    assert all(
                        t.equal(v.detach(), anchor["model/" + n])
                        for n, v in tr.model.named_parameters()
                    )
                    del anchor
                if (update - k) % 60 == 0:
                    publish(
                        "progress" + str(index),
                        dict(k=T(update)),
                        dict(wave="timing", W=update, instrument=instrument),
                    )
                if instrument and mode == "formation":
                    snapshot()
                if update == k + 1:
                    if instrument:
                        for name, v in weights(tr).items():
                            assert after is not None and t.equal(v, after[name])

                    else:
                        after = {n: v.clone() for n, v in weights(tr).items()}
            assert tr.global_step == stop
            for name, v in tr.model.named_parameters():
                assert t.equal(v.detach(), end["model/" + name]), "anchor mismatch"
            publish(
                ("observed" if instrument else "untouched") + str(k),
                dict(step=T(stop, I)),
                dict(
                    W=k,
                    anchor=stop,
                    updates=stop - k,
                    exact=True,
                    verified=stop - k + 1,
                ),
            )
        ensure_training()
        if mode == "formation":
            assert len(rows0) == 241
            with t.no_grad(), evaluation():
                film = stackmap(rows0)
                case = loadpart("trajectory")["case"][reps]
                v = film["full"][:, case]
                assert case.sum() == 3
                det = v[:, :, 0]
                flips = (
                    (det[1:] * det[:-1] < 0)
                    & (det[1:].abs() > 1e-7)
                    & (det[:-1].abs() > 1e-7)
                )
                film["clamp"] = stack(shifts)
                film["behavior"] = stack(grid)
                assert len(shifts) == len(grid) == 240
                change = film["behavior"]
                first = change[:, [8, 4, 2, 1]] - change[:, :1]
                last = change[:, -1:] - change[:, [7, 11, 13, 14]]
                valid = (first.abs() > T([1e-7, 0.001])) & (
                    last.abs() > T([1e-7, 0.001])
                )
                necessary = (
                    ((film["clamp"] * det[:-1, None]) > 0)
                    & flips[:, None]
                    & (film["clamp"].abs() > 1e-7)
                )
                report(
                    "film" + str(k),
                    film,
                    "timing",
                    "paired verified formation",
                    [3, 4, 5],
                    W=k,
                    changes=flips.sum(0),
                    indexing="0 live, 1 frozen embedding, 2..16 old B0..B14 increments",
                    prevented=necessary.sum(0),
                    dates=t.where(flips.any(1))[0] + k + 1,
                    order=((first * last < 0) & valid).sum(0),
                    resolved=valid.sum(0),
                    conditionalCost=change[flips.any(1)][:5, :, :, 1],
                    trajectory=v[:, :, [0, 1, 5]],
                    substitution=film["swap"][1:, :, case, 0][flips.any(1)][:16],
                )
        elif mode == "exitCredit":
            with t.no_grad(), evaluation():
                parent_bridge(k, root, after, obs)
        else:
            case = loadpart("rank" + str(k))
            groups = []
            rowsets = [g[:size] for size in (2, 4, 8) for g in case["groups"]]
            g = case["groups"][0]
            rowsets += [g[ar(8) != i] for i in range(8)]
            for index in rowsets:
                resume(tr, root, metadata)
                verify(tr, records[str(k)])
                tr.model.train()
                tr.global_step += 1
                tr.global_train_examples_seen_this_epoch += 96
                tr.global_train_tokens_seen += 196608
                try:
                    groups.append(row_gradient(tr, batch(k + 1), index, obs))
                except SliceMismatch:
                    publish(
                        "remove" + str(k),
                        dict(n=T(0, I)),
                        dict(
                            W=k,
                            wave="credit",
                            available=False,
                            reason="half-batch CE or gradient partition failed after both anchors passed",
                        ),
                    )
                    break
            else:
                with t.no_grad(), evaluation():
                    scratch(k, root, after, obs, groups, case)
        ensure_training()
        finished.append(k)

    Trainer.fit = fit
    with t.enable_grad():
        ladder.train_cmd(
            argparse.Namespace(
                name="dolma17",
                model="60M",
                length="5xC",
                seed=6198,
                s3=False,
                wandb=False,
                load_path=str(Path("step5000-unsharded").resolve()),
                stop_at=None,
                epoch=None,
                eval_on_load=False,
                save_overwrite=False,
                data="dolma17",
            )
        )
    assert finished == [k]


def paired_replay():
    ((k, stop),) = req["segments"]
    if not req["supported"] or (
        mode in ("teachA", "teachB") and "parentrank" + str(k) not in inputs
    ):
        publish(
            "missing" + str(k),
            dict(W=T(k, I)),
            dict(
                W=k,
                available=False,
                reason="missing rank or no visible connected restart and anchor",
            ),
        )
        return
    root = matrices(k)
    state = json.loads(raw("state" + str(k)))
    assert (
        state["tier"] == "full"
        and state["meta"]["cursor"] == 96 * k
        and state["meta"]["accumulation"] == 0
    )
    end = matrices(stop)
    assert len(root) == 396
    unchanged(k, stop, root, end, state["meta"], json.loads(raw("records")))


"""Focal scratch substitutions after both continuations have ended."""


def parent_bridge(k, root, actual, obs):
    # Additional population outcome on the first exit update, after both verified trajectories.
    w = model(root)
    assert abs(rates[k] - obs["lr"]) < 1e-10
    changes = []
    swaps = []
    for (b, h, _, y), (b1, h1, _, _) in zip(layers(w), layers(actual)):
        assert b == b1
        j = members[b]
        a, d, g = keys(b)
        p = [a, d]

        def calculate(v):
            return {
                n: candidate_step(
                    k,
                    w[n],
                    root["m1/transformer." + n],
                    root["m2/transformer." + n],
                    obs["grad"][n] * obs["clip"] * v,
                )
                for n in p
            }

        def output(weights0, x, l):
            u, v = weights0[a].chunk(2)
            D = weights0[d].double().T[j]
            state = tile(
                t,
                x[reps, 0].double(),
                u[j].double() * l,
                v[j].double() * l,
                D,
                j,
                allowed,
                b,
            )
            return join2(state["base"].mean(0) * norm(D), state["det"].mean(0))

        before = output(w, h, w[g])
        local0 = output(actual, h, w[g]) - before
        carry = output(calculate(0), h, w[g]) - before
        full = output(calculate(1), h, w[g]) - before
        change = full - carry
        incoming = output(w, h1, w[g]) - before
        context = output(w, h1, actual[g]) - before
        total = output(actual, h1, actual[g]) - before
        changes.append(
            join2(
                local0,
                carry,
                change,
                change,
                change,
                change,
                change,
                (full - local0).abs(),
            )
        )
        swaps.append(join2(incoming, context - incoming, total - context, total))
    changes = cat(changes)
    swaps = cat(swaps)
    common_null(
        dict(
            changes=changes,
            swaps=swaps,
            address=ids,
            support=changes.isfinite().all((1, 2)),
        )
    )
