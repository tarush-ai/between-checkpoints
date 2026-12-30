"""Disposable calibration and externally sealed blind controls. No endpoint qualification."""

import time, traceback
from pathlib import Path
import torch
from runtime import D, idx, gen, timed, tick, fetch, blob
from manifest import put, read, sha, ASSAYS, TASKS, tag, KS, HERE
from calibration import previous
from decoder import Model
from banks import load
from tokenizer_gpu import BPE
from controls import make
from search import Problem, tariff, schedule, search, shuffle
from freeze import reconcile, opaque
from verify_forward import qualify


def equivariance(p, root, entries):
    # Blind re-labelling preserving native layers, site-tied priorities and tie order.
    from search import order

    audited = []
    for key, e in entries.items():
        if e["status"] != "observed":
            assert not e["budget"]["feasible"]
            continue
        v = fetch(root / (key + ".safetensors"), e["evidence"])
        for r in p.routes:
            rec = e["selection"][r]
            n = rec["total"]
            enc = opaque(p, r, n)
            inv = enc.argsort()
            w = p.m.H if r == "head" else p.m.U
            perm = torch.cat(
                [
                    i
                    + torch.randperm(
                        w, device=D, generator=gen(*p.key, r, "relabel", i)
                    )
                    for i in range(0, n, w)
                ]
            )
            back = perm.argsort()
            priorities = perm[order(None, p.m, r, p.key, p.single)]
            score = v.get(r + "_scores")
            if score is not None:
                # Reconstruct per-quartile stable ties, then merge in the original random depth phase.
                shuffled = score[enc[back]]
                layers = back // w
                depth = 4 * layers // p.m.L
                ranks = priorities.clone()
                for q in range(1 if p.single else 4):
                    pos = idx(n)[depth[priorities] == q]
                    seq = priorities[pos]
                    ranks[pos] = seq[
                        shuffled[seq].argsort(stable=True, descending=True)
                    ]
            else:
                ranks = priorities
            assert torch.equal(enc[back[ranks]], v[r + "_order"])
            top = ranks[v[r + "_exact"].argsort(descending=True, stable=True)[: p.need]]
            assert enc[back[top]].tolist() == rec["nominee"]
            norms = v[r + "_norm"][enc[back]]
            for j, (peers, _) in enumerate(p.matched(r, back[top], norms[perm])):
                assert enc[back[perm[peers]]].tolist() == rec["peers"][j]
            for site in top.tolist():
                orig = p.site(r, int(back[site]))
                assert p.site(r, int(inv[enc[back[site]]])) == orig
            audited.append(key)
    return audited


def cell(p, second, root, blind):
    root.mkdir(parents=True, exist_ok=False)
    ks = KS if blind else (8,)
    rates, elapsed = timed(lambda: tariff(p, second))
    put(root / "timing.json", rates)
    pricing = (
        rates
        if blind
        else dict(stable=False, tariff={k: v / 2 for k, v in rates["tariff"].items()})
    )
    plan = schedule(p, pricing, ks)
    put(root / "prefix.json", plan)
    entries = search(p, pricing, plan, root, ks)
    reconcile(p, root, entries, pricing, plan, ks, blind)
    audit = equivariance(p, root, entries) if blind else None
    result = dict(
        entries=entries,
        tariff_ms=elapsed,
        rounds=len(rates["rounds"]),
        tariff_stable=rates["stable"],
        relabelled=audit,
        engineering_only=not blind,
        precision=str(p.m.E.dtype),
    )
    put(root / "result.json", result)
    print(
        "cell", root, len(entries), elapsed, result["rounds"], result["tariff_stable"]
    )


def execute(mode, args, master, cache, out):
    if mode == "oracle":
        from oracle import verify
        from prose import make as docs

        key, bank, prose, sealhash, keyhash = args
        base = previous(key)
        seal = read(HERE / "seal.json")
        assert sha(HERE / "seal.json") == sealhash
        for n, h in seal["files"].items():
            assert sha(base / n) == h
        assert all(sha(HERE / n) == h for n, h in seal["frozen_source"].items())
        a = read(previous(bank) / "assets.json")["models"]["dolma60"]
        m = Model(cache / "dolma60", a)
        codec = BPE(cache / "dolma60", a["policy"])
        put(out / "verification-docs.json", docs(cache, previous(prose), codec, True))
        res, elapsed = timed(
            lambda: verify(
                m, codec, master, base, out, HERE / "verifier-key.json", keyhash
            )
        )
        assert m.before == m.checksum()
        put(out / "verified.json", dict(result=res, elapsed_ms=elapsed, seal=sealhash))
        print(res["recovered"], elapsed)
        return
    bank, prose, *only = args
    b = previous(bank)
    meta = read(b / "assets.json")["models"]
    book = read(b / "book.json")
    if mode == "validation":
        for name in only or sorted(meta, key=lambda k: k != "dolma60"):
            tick()
            try:
                m = Model(cache / name, meta[name])
                batch = load(b, book, name, "pilot", "M019")
                results, elapsed = timed(lambda: qualify(m, batch))
                put(
                    out / (name + ".json"),
                    dict(
                        results=results,
                        elapsed=elapsed,
                        weights=m.before,
                        precision=str(m.E.dtype),
                        diagnostic=name == "pythia70",
                    ),
                )
                print("passed", name, results[0])
                del m
            except Exception:
                print("parity failure", name)
                traceback.print_exc()
        return
    if mode == "blind":
        from prose import make as docs

        m = Model(cache / "dolma60", meta["dolma60"])
        assert read(previous(only[0]) / "dolma60.json")["weights"] == m.before
        codec = BPE(cache / "dolma60", meta["dolma60"]["policy"])
        put(out / "discovery-docs.json", docs(cache, previous(prose), codec, False))
        problems = [
            make(m, t, codec, master) for t in shuffle(list(ASSAYS), master, "controls")
        ]
        for p in problems:
            put(
                out / (p.task + ".input.json"),
                dict(
                    digest=blob(
                        out / (p.task + ".safetensors"),
                        dict(zip(["x", "mask", "label"], p.data)),
                    )
                ),
            )
        for p in problems:
            cell(p, None, out / tag(m.name, p.task, "control"), True)
        assert m.before == m.checksum()
        put(out / "complete.json", dict(controls=list(ASSAYS), model=m.before))
        return
    assert mode == "pilot"
    qualified = {}
    for key in only:
        for name in meta:
            f = previous(key) / (name + ".json")
            if f.exists():
                qualified[name] = read(f)["weights"]
    import runtime

    tiers = [
        ["dolma60", "pythia70", "bhanu98", "mojo162", "cerebras111"],
        ["dolma20", "dolma90", "dclm60", "fineweb60"],
    ]
    ordered = [
        n for tier in tiers for n in shuffle(tier, master, "tier") if n in qualified
    ]
    queue = [(n, "M019") for n in ordered]
    tasks = {
        n: shuffle([u for u in TASKS if u != "M019"], master, n, "tasks")
        for n in ordered
    }
    for i in range(6):
        for name in shuffle(ordered, master, "sweep", i):
            queue.append((name, tasks[name][i]))
    put(out / "queue.json", dict(queue=queue, qualifications=qualified))
    paused = previous("pilot")
    pins = {
        "bhanu98.M019.pilot/activation.8.safetensors": "a4ffe16c3e4b78313ac52c0ad9bdda81848e23bc606c3b5934927ebffb68dce5",
        "bhanu98.M019.pilot/attribution.8.safetensors": "991cbc44f929f5edead4d8db563dd2c9981242c62faca405de0c3cd498733dc8",
        "bhanu98.M019.pilot/prefix.json": "4e2891dbf249a9382887c066235d74c3c236b3e5445acecc1c5a993c6d274a50",
        "bhanu98.M019.pilot/random.8.safetensors": "9d677acdeae31345b59831e6981f190d31ba7139812d73ff1dcc1bef60a75834",
        "bhanu98.M019.pilot/result.json": "eeb7d7f8d5b2dcd9fb8eab3bc45ce93f6936513be93a403e3483de7754c8730c",
        "bhanu98.M019.pilot/timing.json": "44dfa68f0c697bba4d038e008754bf5e17c338507d5fc7ff9962b17dba8e367b",
        "cerebras111.M019.pilot/activation.8.safetensors": "a11a6bed07637593adcfabc71ee21cbb8b4c947fe3342898d6d5f68fef0c7605",
        "cerebras111.M019.pilot/attribution.8.safetensors": "ce7b22dba9ff58506eb91767cf0b7d7cf068d65d484616242bcd7496f77f3392",
        "cerebras111.M019.pilot/prefix.json": "e89b78a4d97e8c6cfb0a10b081b96326040882bd4a6d62ce395d5de58851c6fd",
        "cerebras111.M019.pilot/random.8.safetensors": "0f61df4c88cb9d98ccf7a1fa697140520cd1213a8c63cde0e30cbb9188c63027",
        "cerebras111.M019.pilot/result.json": "fb72357706900094ebed13ae639379fbf9407f42c136ec69c3c9e33674dac6b1",
        "cerebras111.M019.pilot/timing.json": "d69b1715835c5b47b48c37a4e2fbd784946903661ab559ad5e98981986f86567",
        "dolma60.M019.pilot/activation.8.safetensors": "2fcee3ad620205382d43a7e76a3aba8fbca5e7854d0a6e98232b482bf5d8512a",
        "dolma60.M019.pilot/attribution.8.safetensors": "b7a9b9b594607e261b1f45ae0fb86f09d84e7aea514c3ecabff4274f5659b24b",
        "dolma60.M019.pilot/prefix.json": "160a73c66b65c5cc1499f80562f1b52f20269db7a3b9351aa00610a56fed636f",
        "dolma60.M019.pilot/random.8.safetensors": "da416b0acf6f44a700a3624556c992574cff9f942d061fb59f1a017e7e236445",
        "dolma60.M019.pilot/result.json": "61e5ab7f64d0808eb73d0b7e04b60eaff90376604eef474260888950631a9255",
        "dolma60.M019.pilot/timing.json": "7bd2803fa9831dc6f1a2b49506e448b52ea603f825e52e22c49e46a1b4889632",
        "mojo162.M019.pilot/activation.8.safetensors": "0bf6bee0f00a2fc2b2812b7d29d4276a642eceb5cfa5088707c820343f89952f",
        "mojo162.M019.pilot/attribution.8.safetensors": "7767b55e454d0f5076a120d481553b5377d142f885c5ad4e4b262f1584c99650",
        "mojo162.M019.pilot/prefix.json": "d2df9a860e3adce5de62c11bdb5c06106ad887f2842d0dfa79194a51a8042ddf",
        "mojo162.M019.pilot/random.8.safetensors": "d2da14473ea1c20d7ae9d79c2be0a686b57f6e12039ac247ce6222cdb81ba6a2",
        "mojo162.M019.pilot/result.json": "e0beaeb6302cc320ba900de8bd64e850693018a57cce64254b28e3d525b4af26",
        "mojo162.M019.pilot/timing.json": "d77bc047c245b803fefaddf795cd86868dd58f5a7005f4725514ee817ca5aa51",
        "pythia70.M019.pilot/activation.8.safetensors": "2b6b295e7e3dd2e82efbe9b0348e37d09b61e298f4a260b0b119bfb732b20786",
        "pythia70.M019.pilot/attribution.8.safetensors": "813522f2de9ab4ee3250897f88e7842f64fe5dcd2199793a4e4cf42d593e6750",
        "pythia70.M019.pilot/prefix.json": "7164d991bdab6aa0765dcc576b6d54807eda67d53fde4c476c5060a86ec0d159",
        "pythia70.M019.pilot/random.8.safetensors": "f329bcd521248fc46d5ff213347474adc483409cc626081d24ebc0db2fd77698",
        "pythia70.M019.pilot/result.json": "9008fe37a820529431028ad1c746d9f3e3bcfca0f4ca389fb2e9f54ca5ad3aee",
        "pythia70.M019.pilot/timing.json": "082fe9cc5527e4c720153819eb7f6afb7cfea6d33bb59dd22d01813e653820cc",
        "queue.json": "57d8fb6c7f2b3cace36c7517c666a370aa5c6a7daaa99c4e73e94d461b196bcd",
    }
    assert all(sha(paused / n) == h for n, h in pins.items())
    assert read(out / "queue.json") == read(paused / "queue.json")
    incomplete = [
        (n, t)
        for n, t in queue
        if not (paused / tag(n, t, "pilot") / "result.json").exists()
    ]
    first = [x for x in incomplete if x[1] == "M019"]
    seen = {"M019"}
    for x in incomplete:
        if x[1] not in seen and x != ("bhanu98", "M033"):
            first.append(x)
            seen.add(x[1])
    resume = first + [x for x in incomplete if x not in first]
    assert len(resume) == 58 and len(seen) == 7
    assert resume[0] == ("dolma20", "M019")
    resume = resume[1:]
    cover = [("dolma20", "M033")]
    for t in dict.fromkeys(t for n, t in resume if t not in ("M019", "M033")):
        cover.append(next(x for x in resume if x[1] == t and x[0] != "pythia70"))
    resume = cover + [x for x in resume if x not in cover]
    assert len(set(resume)) == len(resume) == 57
    earlier = {
        "resumed/out/queue.json": "57d8fb6c7f2b3cace36c7517c666a370aa5c6a7daaa99c4e73e94d461b196bcd",
        "resumed/out/resume.json": "39597bcc84716613a9a8337a0c7835d8553a1e137fbb9add9e5704c3781fcdf5",
        "resumed/out/dolma20.M019.pilot/random.8.safetensors": "95886315330a77aaa5ceadf04c99060cfcb6408752121a4098c8ccfda1a94f86",
        "resumed/out/dolma20.M019.pilot/timing.json": "373468c39153429a5c780e42fb13e50f80877f6d30495569d4f034bddbe1508c",
        "resumed/out/dolma20.M019.pilot/prefix.json": "5eb5b721f748476202d95ccf0dbb63d3636c2cd0e6c910c5a7d2f3c0b0c92c4f",
        "resumed/out/dolma20.M019.pilot/activation.8.safetensors": "86ad0d87fc5fc5f91eb7b8bb57fde8b249803ca151e8b7921531ba10ed0bd597",
        "continuation/out/queue.json": "57d8fb6c7f2b3cace36c7517c666a370aa5c6a7daaa99c4e73e94d461b196bcd",
        "continuation/out/resume.json": "3356b9044f67d73b1a29f60da972122427fbfee926f9ae3b4a131562c18888bd",
        "continuation/out/dolma90.M026.pilot/random.8.safetensors": "55b12320137c0295569a25f886c9d4074c4fe0acd34439eb5b751092012a0810",
        "continuation/out/dolma90.M026.pilot/timing.json": "7cb80a6d4bd4b9f6a1f89b9a49acd63033d035d8be11bd6e56a231eb21a702e2",
        "continuation/out/dolma90.M026.pilot/result.json": "89c170769c532c794774565ea378e82720986a1aced8604f00e9e18516d94e92",
        "continuation/out/dolma90.M026.pilot/attribution.8.safetensors": "4825c0592fbdd307cab9cf1f26e35c267131d22c1ea1182827e4ee2d2b9eab28",
        "continuation/out/dolma90.M026.pilot/prefix.json": "dc24d8ac877f4b79e50f1f8c43a9b373caca498c5c05603ee58e48676b13a168",
        "continuation/out/dolma90.M026.pilot/activation.8.safetensors": "e939f77788db9990a5e0b9c23417185ae1319caf77be81388877755937a2ce22",
        "continuation/out/dolma20.M033.diagnostic/random.8.safetensors": "666768d4804e2e7af7b0c6b65342f6213c64104e56f209f40a7f9fe71e289f1a",
        "continuation/out/dolma20.M033.diagnostic/timing.json": "7a9cb4a8da4143134a58969518f1e3bc1c124091e9a0057b85d942f31392bdf4",
        "continuation/out/dolma20.M033.diagnostic/result.json": "60a6e17b9b0367271ce1dd81c53751c5408db68107b182743ea2726f98c1d558",
        "continuation/out/dolma20.M033.diagnostic/attribution.8.safetensors": "ada2afe7c2e15ae9b3583cc397be4618db5d5ad516634cb2108e6c3d4fecb95c",
        "continuation/out/dolma20.M033.diagnostic/prefix.json": "df496cadd6c353dd9e6877839f7614dbbf5ed131710f4d00c0f7768dc4d26f64",
        "continuation/out/dolma20.M033.diagnostic/activation.8.safetensors": "5a7a38b3fa1921170ed1600ce484e8cc7649ecb472097d8c043bd561949a9443",
        "continuation/out/mojo162.M031.pilot/random.8.safetensors": "78fc5204141970b99152a04a79a9d492fde8fdc1711cc655b89265ae8b7d0d5a",
        "continuation/out/mojo162.M031.pilot/timing.json": "c7c5f8026910eda06176a6f72119ef1d85ff8cf98f7713a5dc6599c180033f84",
        "continuation/out/mojo162.M031.pilot/result.json": "e1307d6c161fee208071dd4bbc09615733d0aadc62d2741295c01947c12ffacc",
        "continuation/out/mojo162.M031.pilot/attribution.8.safetensors": "e73f07362273f977efb6921f6cb3ac59533b8b2ac5ba57569748aea09c08fd97",
        "continuation/out/mojo162.M031.pilot/prefix.json": "94e126e3dcff3f50462b7c7bc87242336622d7665fc803cbeef642792a179aed",
        "continuation/out/mojo162.M031.pilot/activation.8.safetensors": "40881f37d72961c8c3b2476e8e5a1eabe9b8be849e79ac6c96b36e3cfb2e3f83",
        "continuation/out/dclm60.M027.pilot/random.8.safetensors": "0a66ba85e46a318e02c306f1f443f74bc857cee84935ea0ec83954dea450292a",
        "continuation/out/dclm60.M027.pilot/timing.json": "a1734d4b33a61e485bcf3fcc4d7749be090e8948e85b67adac45f9a9b4eeb7b4",
        "continuation/out/dclm60.M027.pilot/result.json": "97a10cd0213dc26f047ac405350476b56076c79a1a3e81e24591794bcd619c34",
        "continuation/out/dclm60.M027.pilot/attribution.8.safetensors": "339ac4605db9c3c333296f4a5b6c8f79624ba96ffcb9e82df10e9b7c2f20d095",
        "continuation/out/dclm60.M027.pilot/prefix.json": "fa6ebb1fbbdfc1a01feb01cefd051fa0404b92bfeb49ffea9c60bddb51e6e0bd",
        "continuation/out/dclm60.M027.pilot/activation.8.safetensors": "3f949ee0d712e000e54238a51d8b0b35321be69b7e9c5e6ee36f6e2ee452662c",
        "continuation/out/cerebras111.M032.pilot/random.8.safetensors": "8f5601ba509cff9f246a2293b9733ac7b9c61b258b0dd2641ae7b3e6059699df",
        "continuation/out/cerebras111.M032.pilot/timing.json": "adab928f391448a2731880a2a73219530ad67fddfe9abfd3e056699a22362c5d",
        "continuation/out/cerebras111.M032.pilot/result.json": "6729f73eb921d5cbaa4c8439360ed09d0bebcfb967dfb55255ccc4808b6ef142",
        "continuation/out/cerebras111.M032.pilot/attribution.8.safetensors": "b5ff5ad87964714b0664ac391752011be9792618e96a1a8f9689316acf9fa106",
        "continuation/out/cerebras111.M032.pilot/prefix.json": "896470697f1be35bcaf12a07a13f6eef824fb86c9248c7b931d653f7f59fd907",
        "continuation/out/cerebras111.M032.pilot/activation.8.safetensors": "1046d0c8d86f4678555f584a75c6d355a08f49b25aeb4b308b04a459fd5d3ad7",
    }

    import weakref, gc

    for key, h in earlier.items():
        assert sha(Path("..") / key) == h
    old = previous("continuation")
    assert [list(z) for z in resume] == read(old / "resume.json")["remaining"]
    reserve = []
    for name, t in resume:
        suffix = "diagnostic" if t == "M033" and name != "bhanu98" else "pilot"
        if any(
            (previous(job) / tag(name, t, suffix)).exists()
            for job in ("pilot", "resumed", "continuation")
        ):
            continue
        reserve.append((name, t))
    earlier.update(
        {
            "single/out/queue.json": "57d8fb6c7f2b3cace36c7517c666a370aa5c6a7daaa99c4e73e94d461b196bcd",
            "single/out/resume.json": "cb8a69b47ea3c4659f4280ea17ff9cf0d311320b082c65d17492fb1060fbed5a",
            "single/out/fineweb60.M023.pilot/timing.json": "c5728c65830fc25855a884756433d61cee8f680490e511d4d60b6222c731264d",
            "single/out/fineweb60.M023.pilot/prefix.json": "711cf02cca1818f84fd73a4abac3114c1f18b5b1752f932316e976e853203130",
            "single/out/fineweb60.M023.pilot/attribution.8.safetensors": "9289cc243f4b295f012e24545b2a5caebbe974133be4ff032913568441c2b171",
            "single/out/fineweb60.M023.pilot/activation.8.safetensors": "90ad0ce75e2ea4247e0b1d7b89dbfd6a5e46b78b5390acd8d62323648983e733",
            "single/out/fineweb60.M023.pilot/random.8.safetensors": "0e3ee98c51b8c8500fb7d4afdc29a8ead2976d4f0cb80666d29af26fd28e4f75",
            "single/out/fineweb60.M023.pilot/result.json": "0ba9f130dfc4c6f16b0250dc3bd0f43d2fc0d3be942f73b506a3a239fb0c4e25",
        }
    )
    assert all(sha(Path("..") / k) == h for k, h in earlier.items())
    assert read(previous("single") / "resume.json")["remaining"] == [
        list(x) for x in reserve
    ]
    reserve = [
        (n, t)
        for n, t in reserve
        if t == "M019" and not (previous("single") / tag(n, t, "pilot")).exists()
    ]
    assert reserve == [("dclm60", "M019"), ("fineweb60", "M019"), ("dolma90", "M019")]
    put(
        out / "resume.json", dict(remaining=reserve, prior_hashes=pins, earlier=earlier)
    )
    taps = {}
    for name, t in reserve:
        if time.time() + 118 >= runtime.DEADLINE:
            print("stop before cell", name, t)
            break
        detail = t == "M033" and name != "bhanu98"
        use = b / "partial" if detail else b
        cells = read(use / "book.json") if detail else book
        if any(
            cells["banks"][k + "." + t]["status"] != "ready"
            for k in ("pilot", "repeat")
        ):
            print("unsupported", name, t)
            continue
        key = tag(name, t, "diagnostic" if detail else "pilot")
        baseline = torch.cuda.memory_allocated()
        m = Model(cache / name, meta[name])
        assert m.before == qualified[name]
        ref = weakref.ref(m)
        p, q = [
            Problem(m, t, load(use, cells, name, k, t), master)
            for k in ("pilot", "repeat")
        ]
        cell(p, q, out / key, False)
        assert m.checksum() == m.before
        p = q = m = None
        gc.collect()
        torch.cuda.synchronize()
        gc_before = torch.cuda.memory_allocated()
        clear = getattr(torch._C, "_cuda_clearCublasWorkspaces", None)
        if clear is not None:
            clear()
        torch.cuda.empty_cache()
        after = torch.cuda.memory_allocated()
        print(
            "residency",
            key,
            ref() is None,
            baseline,
            gc_before,
            after,
            clear is not None,
        )
        assert ref() is None and after <= baseline, (key, baseline, after)
        taps[key] = dict(
            verified=qualified[name],
            released=True,
            workspace_clear=clear is not None,
            after_gc=gc_before,
            before_bytes=baseline,
            after_bytes=after,
        )
        put(out / key / "residency.json", taps[key])
    put(out / "postcheck.json", taps)
