"""Ai2 DataDecide step replay. Run with torchrun, one process per GPU."""

import argparse
import copy
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import torch
from blake3 import blake3

sys.path.insert(0, str(Path("scripts").resolve()))
import ladder
from olmo.data.iterable_dataset import IterableDataset
from olmo.train import Trainer
from verify import verify

import deterministic

_buffer = None


def digest(t):
    """Same BLAKE3 bytes in bounded, reusable pinned chunks."""
    global _buffer
    x = t.detach().contiguous().reshape(-1).view(torch.uint8)
    if x.device.type == "cpu" or x.numel() < 1024 * 1024:
        return blake3(x.cpu().numpy()).hexdigest()
    if _buffer is None:
        _buffer = torch.empty(128 * 1024 * 1024, dtype=torch.uint8, pin_memory=True)
    h = blake3(max_threads=12)
    for chunk in x.split(_buffer.numel()):
        dest = _buffer[: chunk.numel()]
        dest.copy_(chunk)
        h.update(dest.numpy())
    return h.hexdigest()


def groups(tr):
    sd = tr.optim.state_dict()
    return {
        "weights": {k: digest(v) for k, v in tr.model.named_parameters()},
        "moments": {
            str(i): {k: digest(t) for k, t in state.items()}
            for i, state in sd["state"].items()
        },
        "groups": sd["param_groups"],
    }


def state(tr):
    rng = tr.trainer_state_dict()["rng"]
    return dict(
        **groups(tr),
        rng={
            k: digest(v)
            if torch.is_tensor(v)
            else hashlib.sha256(pickle.dumps(v)).hexdigest()
            for k, v in rng.items()
        },
        step=tr.global_step,
        cursor=tr.global_train_examples_seen_this_epoch,
        tokens=tr.global_train_tokens_seen,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("label")
    p.add_argument("--mode", choices=["A", "B", "train"], default="A")
    p.add_argument("--det", action="store_true")
    p.add_argument("--strict", action="store_true")
    p.add_argument("--plain", action="store_true")
    p.add_argument("--observe", action="store_true")
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--resume")
    a = p.parse_args()
    assert a.label.isalnum()
    if a.mode == "train" and not (1 <= a.steps <= 12):
        p.error("This parity fixture covers only the first 12 updates")
    path = Path("out") / a.label
    path.mkdir(parents=True, exist_ok=False)
    if a.strict:
        deterministic.configure()
    # Records are packed in already-shuffled order, retaining native filter and collation.
    IterableDataset._build_global_indices = lambda self: np.arange(
        self.total_size, dtype=np.uint32
    )
    ladder.find_latest_checkpoint = lambda *_: None
    original = ladder.config_from_args

    def config(args):
        c = original(args)
        c.save_folder = str(path.resolve())
        c.remote_save_folder = None
        c.evaluators = []
        c.stop_at = a.steps
        c.data.num_workers = 0
        c.data.paths = [
            str(Path("tokens.bin" if a.mode == "train" else "batch0.bin").resolve())
        ]
        assert c.device_train_microbatch_size == 48 and c.global_train_batch_size == 96
        return c

    ladder.config_from_args = config
    fit = Trainer.fit

    def run(tr):
        if not a.resume:
            verify(0, path / "step0-unsharded")
        blocks = tr.model.transformer.blocks
        for b in blocks:
            assert b.flash_attn_func is not None
        if a.det or a.strict:
            deterministic.attach(tr, strict=a.strict)
        records = path / "records.jsonl"
        emit = lambda data: print(json.dumps(data), file=records.open("a"), flush=True)
        if a.mode == "train":
            if a.observe:

                def observe(j):
                    def hook(mod, args, out):
                        with torch.no_grad():
                            # Read native post-SwiGLU activations at every layer.
                            y = out.detach().float().view(-1, out.shape[-1])
                            stats = torch.stack(
                                (y.mean(0), y.abs().amax(0), (y > 0).float().mean(0))
                            )
                            with (path / "observer.bin").open("ab") as f:
                                f.write(stats.cpu().numpy().tobytes())

                    return hook

                for j, b in enumerate(blocks):
                    b.act.register_forward_hook(observe(j))
            if a.plain:
                return fit(tr)
            step = tr.train_step

            def measured(batch, *args, **kw):
                result = step(batch, *args, **kw)
                emit(
                    dict(
                        **state(tr),
                        input=digest(batch["input_ids"]),
                        mask=digest(batch["instance_mask"]),
                        loss=result["train/CrossEntropyLoss"],
                    )
                )
                return result

            tr.train_step = measured
            return fit(tr)
        batch = next(iter(tr.train_loader))
        tr.dist_model.train()
        tr.global_step = 1
        tr.global_train_examples_seen_this_epoch = 96
        tr.global_train_tokens_seen = 96 * 2048
        if a.mode == "B":
            from isolate import isolate

            return isolate(tr, batch, emit)
        init = copy.deepcopy(tr.model.state_dict())
        opt = copy.deepcopy(tr.optim.state_dict())
        rng = tr.trainer_state_dict()["rng"]

        def block(j):
            def record(m, x, y):
                trace["forward"].append(digest(y[0]))

                def backward(g):
                    trace["backward"].append([j, digest(g)])

                y[0].register_hook(backward)

            return record

        for j, b in enumerate(blocks):
            b.register_forward_hook(block(j))
        forward = tr.model_forward

        def traced(*args, **kw):
            out = forward(*args, **kw)
            trace["logits"].append(digest(out[2]))
            trace["loss"].append(digest(out[0]))
            return out

        tr.model_forward = traced
        clip = tr.optim.clip_grads_and_collect_metrics
        grads = lambda: {k: digest(v.grad) for k, v in tr.model.named_parameters()}

        def clipped(*args, **kw):
            trace["accumulated"] = grads()
            result = clip(*args, **kw)
            trace["clipped"] = grads()
            return result

        tr.optim.clip_grads_and_collect_metrics = clipped
        for i in range(a.repeat):
            tr.model.load_state_dict(init)
            tr.optim.load_state_dict(copy.deepcopy(opt))
            tr.restore_rng_state(rng)
            before = tr.trainer_state_dict()["rng"]
            assert all(
                torch.equal(x, rng[k])
                if torch.is_tensor(x)
                else pickle.dumps(x) == pickle.dumps(rng[k])
                for k, x in before.items()
            )
            trace = dict(
                input=digest(batch["input_ids"]),
                mask=digest(batch["instance_mask"]),
                initial=groups(tr)["weights"],
                forward=[],
                backward=[],
                logits=[],
                loss=[],
            )
            result = tr.train_step(batch)
            trace.update(state(tr))
            emit(trace)
            print(
                "A",
                i,
                result.get("train/CrossEntropyLoss"),
                result.get("optim/total_grad_norm"),
                flush=True,
            )

    Trainer.fit = run
    ladder.train_cmd(
        argparse.Namespace(
            name="dolma17",
            model="60M",
            length="5xC",
            seed=6198,
            s3=False,
            wandb=False,
            load_path=str(Path(a.resume).resolve()) if a.resume else None,
            stop_at=None,
            epoch=None,
            eval_on_load=False,
            save_overwrite=False,
            data="dolma17",
        )
    )


if __name__ == "__main__":
    main()
