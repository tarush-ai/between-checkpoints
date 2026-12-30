"""CUDA requirements, timing and local tensors for the bounded searches."""

import hashlib
import os
import platform
import time
from pathlib import Path

from manifest import digest, require, seed, sha

D = "cuda:0"


def gpu():
    import torch

    require(
        platform.system() == "Linux"
        and torch.cuda.is_available()
        and torch.cuda.device_count() == 1
        and torch.version.cuda,
        "single CUDA device only",
    )
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True)
    return torch


DEADLINE = float("inf")


def tick():
    require(time.time() < DEADLINE, "stop and preserve")


def gen(*key):
    import torch

    return torch.Generator(device=D).manual_seed(seed(*key))


def idx(n):
    import torch

    return torch.arange(n, device=D)


def ten(data, **kw):
    import torch

    return torch.tensor(data, device=D, **kw)


def finite(*xs):
    import torch

    require(
        all(x.is_cuda for x in xs)
        and bool(torch.stack([torch.isfinite(x).all() for x in xs]).all()),
        "nonfinite or host",
    )


def blob(path, tensors):
    from safetensors.torch import save_file

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    require(
        not path.exists() and all(t.is_cuda for t in tensors.values()),
        "immutable CUDA transport",
    )
    tmp = path.with_suffix(".partial")
    require(not tmp.exists(), "unfinished write")
    save_file(
        {k: v.detach().contiguous().to("cpu", copy=True) for k, v in tensors.items()},
        str(tmp),
    )
    h = sha(tmp)
    os.link(tmp, path)
    tmp.unlink()
    require(sha(path) == h, "transport")
    return h


def fetch(path, h):
    from safetensors.torch import load_file

    require(sha(path) == h, "tensor digest")
    return load_file(str(path), device=D)


def tensor_id(w):
    # Hash transported, unchanged FP32 bytes. No host-side numerical operations.
    return digest(
        {
            k: [
                list(v.shape),
                hashlib.sha256(
                    v.detach().contiguous().cpu().numpy().tobytes()
                ).hexdigest(),
            ]
            for k, v in w.items()
        }
    )


def timed(fn):
    import torch

    tick()
    torch.cuda.synchronize()
    start = time.monotonic()
    e, f = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e.record()
    value = fn()
    f.record()
    f.synchronize()
    return value, [e.elapsed_time(f), 1000 * (time.monotonic() - start)]
