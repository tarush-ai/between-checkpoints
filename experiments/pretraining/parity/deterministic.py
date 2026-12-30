"""Opt-in controls for the pinned one-rank DataDecide implementation."""

import os
from functools import partial

import torch


def configure():
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
        raise RuntimeError("Set CUBLAS_WORKSPACE_CONFIG before launching torchrun")
    # Triton 2.3.1 FileCacheManager.put uses random.randint for temporary
    # file names on cache misses. Only redirect that module's binding.
    import random

    import triton.runtime.cache as cache

    class TempNames(random.SystemRandom):
        calls = 0

        def randint(self, a, b):
            self.calls += 1
            return super().randint(a, b)

    import atexit

    names = TempNames()
    cache.random = names
    atexit.register(lambda: print("TRITON_TEMP_NAMES", names.calls, flush=True))
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def attach(trainer, strict=False):
    for block in trainer.model.transformer.blocks:
        if block.flash_attn_func is None:
            raise RuntimeError("Missing expected FlashAttention path")
        block.flash_attn_func = partial(block.flash_attn_func, deterministic=True)
    if strict:
        # Iterator construction consumes the default CPU RNG even with no workers.
        # This loader has no random transforms. Its sample order is fixed separately.
        trainer.train_loader.generator = torch.Generator().manual_seed(trainer.cfg.seed)
