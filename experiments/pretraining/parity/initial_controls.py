"""Opt-in controls for the pinned one-rank DataDecide implementation."""

import os
from functools import partial

import torch


def configure():
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
        raise RuntimeError("Set CUBLAS_WORKSPACE_CONFIG before launching torchrun")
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
