"""Single rank, strict full-stream runs. Launch only from a fresh staged directory."""

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path
from probe import (
    ladder,
    Trainer,
    IterableDataset,
    deterministic,
    np,
    torch,
    digest,
    state,
)
from compare import compare, configuration, native
from pack import inputs, sha

OUT = Path("out")
REF = OUT / "Reference"
REPLAY = OUT / "Replay"
END = 29052
# Short branches start from the observed replay. Compare to its uninterrupted bytes.
PLAN = {
    "Reference": (0, END),
    "Replay": (0, END),
    "Warm": (285, 295),
    "Middle": (15000, 15010),
    "Tail": (29042, END),
    "Plain": (29042, END),
}
EXTRA = {12, 285, 295, 15010, 29042}
STRIDE = 2 * 16 * 3 * 1536 * 4


def checkpoint(folder, t):
    return folder / f"step{t}-unsharded"


def historical(ck, t, refs):
    weights = torch.load(ck / "model.pt", map_location="cpu", weights_only=True)
    got = {}
    for k, v in weights.items():
        a = v.contiguous().numpy()
        got[k.removeprefix("module.")] = [
            str(a.dtype),
            list(a.shape),
            hashlib.sha256(a).hexdigest(),
        ]
    bad = sorted(k for k in refs.keys() | got.keys() if refs.get(k) != got.get(k))
    result = dict(
        step=t,
        different=bad,
        matched=sum(got.get(k) == v for k, v in refs.items()),
        tensors=got,
    )
    (ck.parent / f"ai2-{t}.json").write_text(json.dumps(result))
    print("AI2", t, result["matched"], len(refs), flush=True)
    if t == 0 and bad:
        raise ValueError("initialization mismatch")


def main(label):
    start, stop = PLAN[label]
    path = OUT / label
    observed = label not in ("Reference", "Plain")
    resume = str(checkpoint(REPLAY, start).resolve()) if start else None
    if path != REF:
        assert (REF / "complete").exists()
    if start:
        assert (REPLAY / "complete").exists()
    path.mkdir(parents=True)
    deterministic.configure()
    m, _ = inputs(Path("."))
    assert sha("tokens.bin") == Path("tokens.sha256").read_text().split()[0]
    IterableDataset._build_global_indices = lambda ds: np.arange(
        ds.total_size, dtype=np.uint32
    )
    ladder.find_latest_checkpoint = lambda *_: None
    original = ladder.config_from_args

    def config(args):
        c = original(args)
        c.save_folder = str(path.resolve())
        c.remote_save_folder = None
        c.evaluators = []
        c.stop_at = stop
        c.data.num_workers = 0
        c.data.paths = [str(Path("tokens.bin").resolve())]
        return c

    ladder.config_from_args = config
    fit = Trainer.fit

    def run(tr):
        configuration(path, stop, resume)
        assert tr.global_step == start and tr.max_steps == max(start, 29032)
        deterministic.attach(tr, strict=True)
        prefix = [
            json.loads(line)
            for line in Path("H/records.jsonl").read_text().splitlines()
        ]
        assert len(prefix) == 12
        if path != REF:
            source = (REF / "records.jsonl").open()
            for _ in range(start):
                next(source)
        if observed:
            # Seal 250-update files for incremental verified offload.
            obs = (path / "observer.partial").open("xb")
            segment_start = start
            if start:
                base = start // 250 * 250
                previous = (REPLAY / f"observer-{base:05d}.bin").open("rb")
                previous.seek((start - base) * STRIDE)

            def hook(module, args, out):
                with torch.no_grad():
                    y = out.detach().float().view(-1, out.shape[-1])
                    stats = torch.stack(
                        (y.mean(0), y.abs().amax(0), (y > 0).float().mean(0))
                    )
                    obs.write(stats.cpu().numpy().tobytes())

            for block in tr.model.transformer.blocks:
                block.act.register_forward_hook(hook)

        def boundary(t):
            here = checkpoint(path, t)
            if str(t) in m["refs"]:
                historical(here, t, m["refs"][str(t)]["tensors"])
            if t == 12:
                native(checkpoint(Path("H"), 12), here)
            if path != REF:
                native(checkpoint(REF, t), here)
            if t == 12:
                (path / "prefix-ok").touch()

        if not start:
            boundary(0)
        save = tr.save_unsharded_checkpoint

        def saved():
            result = save()
            boundary(tr.global_step)
            return result

        tr.save_unsharded_checkpoint = saved
        step = tr.train_step
        log = (path / "records.jsonl").open("x")
        started = time.monotonic()
        hashing = 0.0

        def measured(batch, *args, **kwargs):
            nonlocal hashing, obs, segment_start
            result = step(batch, *args, **kwargs)
            t = tr.global_step
            before = time.monotonic()
            try:
                row = dict(
                    **state(tr),
                    input=digest(batch["input_ids"]),
                    mask=digest(batch["instance_mask"]),
                    loss=result["train/CrossEntropyLoss"],
                )
                line = json.dumps(row, allow_nan=False)
                print(line, file=log, flush=True)
                actual = json.loads(line)
                assert row["cursor"] == t * 96 and row["tokens"] == t * 96 * 2048
                if t <= 12:
                    compare(prefix[t - 1], actual, path)
                if path != REF:
                    compare(json.loads(next(source)), actual, path)
                if observed:
                    obs.flush()
                    assert obs.tell() == (t - segment_start) * STRIDE
                    if start:
                        with (path / "observer.partial").open("rb") as f:
                            f.seek((t - start - 1) * STRIDE)
                            assert f.read(STRIDE) == previous.read(STRIDE), (
                                "observer mismatch"
                            )
                    if t % 250 == 0 or t == stop:
                        obs.close()
                        (path / "observer.partial").rename(
                            path / f"observer-{segment_start:05d}.bin"
                        )
                        segment_start = t
                        if t < stop:
                            obs = (path / "observer.partial").open("xb")
            except Exception:
                torch.save(batch, path / "failed-batch.pt")
                save()
                raise
            hashing += time.monotonic() - before
            if t in EXTRA and t != stop:
                saved()
            if t in (12, 100) or t % 250 == 0 or t == stop:
                elapsed = time.monotonic() - started
                free = shutil.disk_usage(".").free
                print(
                    "COST",
                    label,
                    t,
                    elapsed,
                    hashing,
                    (t - start) * 196608 / elapsed,
                    free,
                    flush=True,
                )
                assert free > 4e9
            if Path("budget-stop").exists():
                if not checkpoint(path, t).exists():
                    save()
                raise RuntimeError("budget stop")
            return result

        if label != "Plain":
            tr.train_step = measured
        fit(tr)
        assert tr.global_step == stop
        assert checkpoint(path, stop).is_dir()
        if observed:
            obs.close()
        log.close()

    Trainer.fit = run
    try:
        ladder.train_cmd(
            argparse.Namespace(
                name="dolma17",
                model="60M",
                length="5xC",
                seed=6198,
                s3=False,
                wandb=False,
                load_path=resume,
                stop_at=None,
                epoch=None,
                eval_on_load=False,
                save_overwrite=False,
                data="dolma17",
            )
        )
        assert (path / f"ai2-{stop}.json").exists() or start or stop == 12
        (path / "complete").touch()
    except BaseException:
        (path / "failed").touch()
        raise


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("label", choices=PLAN)
    main(p.parse_args().label)
