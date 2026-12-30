"""Nested CUDA intervals. Never add these to inclusive charged timings."""

import torch
from contextlib import contextmanager

pending = []


@contextmanager
def section(label):
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    try:
        yield
    finally:
        b.record()
        pending.append((label, a, b))


def finish():
    torch.cuda.synchronize()
    by = {}
    for label, a, b in pending:
        by.setdefault(label, []).append(a.elapsed_time(b))
    pending.clear()
    return by
