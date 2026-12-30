"""Compare independently serialized final states. Do not compare path-dependent metadata."""

import sys
from pathlib import Path

import numpy as np
import torch


def check(a, b, path=""):
    if type(a) != type(b):
        raise ValueError((path, type(a), type(b)))
    if isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for k, v in a.items():
            check(v, b[k], path + "/" + str(k))
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            check(x, y, path + "/" + str(i))
    elif torch.is_tensor(a):
        assert (
            a.dtype == b.dtype
            and a.shape == b.shape
            and torch.equal(
                a.contiguous().reshape(-1).view(torch.uint8),
                b.contiguous().reshape(-1).view(torch.uint8),
            )
        ), path
    elif isinstance(a, np.ndarray):
        assert (
            a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
        ), path
    else:
        assert a == b, path


def load(label, file):
    # Only use for checkpoints generated on this host.
    d = torch.load(
        Path("out") / label / "step12-unsharded" / file,
        map_location="cpu",
        weights_only=file != "train.pt",
    )
    if file == "train.pt":
        for k in ["checkpoints", "unsharded_checkpoints", "ephemeral_checkpoints"]:
            d.pop(k, None)
    return d


if __name__ == "__main__":
    torch.set_num_threads(4)
    labels = sys.argv[1:] or ["D", "Plain", "D2", "Obs", "Resume"]
    for f in ["train.pt", "model.pt", "optim.pt"]:
        x = load(labels[0], f)
        for label in labels[1:]:
            check(x, load(label, f))
            print(f, labels[0], label, "exact", flush=True)
