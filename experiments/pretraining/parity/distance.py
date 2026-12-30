"""Pairwise FP32 distance after matching batch prefixes, no model execution."""

import json
import sys
from pathlib import Path

import torch

torch.set_num_threads(6)


def read(label, step=12):
    return torch.load(
        Path("out") / label / f"step{step}-unsharded/model.pt",
        map_location="cpu",
        weights_only=True,
    )


def compare(a, b, initial):
    assert a.keys() == b.keys() == initial.keys()
    n = d = bad = 0
    sq = norm = 0.0
    mx = 0.0
    for k, x in a.items():
        y = b[k]
        assert x.dtype == y.dtype == torch.float32 and x.shape == y.shape
        delta = x.double() - y
        sq += delta.square().sum().item()
        norm += (x.double() - initial[k]).square().sum().item()
        mx = max(mx, delta.abs().max().item())
        neq = (x.view(torch.int32) != y.view(torch.int32)).sum().item()
        d += neq
        bad += int(neq > 0)
        n += x.numel()
    return dict(
        total=n,
        differing=d,
        tensors=bad,
        rmse=(sq / n) ** 0.5,
        relative_to_motion=(sq / norm) ** 0.5,
        max_abs=mx,
    )


init = read("D", 0)
for left, right in zip(sys.argv[1::2], sys.argv[2::2]):
    print(
        json.dumps(
            dict(left=left, right=right, **compare(read(left), read(right), init))
        )
    )
