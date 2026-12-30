"""Failures are typed so a missing scientific operand cannot become a null."""
class Invalid(ValueError):
    pass


class MissingProvider(RuntimeError):
    pass


class Unsupported(RuntimeError):
    pass


def require(condition, reason):
    if not condition:
        raise Invalid(reason)


def on_device(device, *values):
    """Reject CPU tensors and cross-device handles recursively."""
    import torch
    require(device.type == "cuda" and device.index is not None, "assigned CUDA ordinal required")
    for x in values:
        if isinstance(x, torch.Tensor):
            require(x.device == device, "foreign tensor")
        elif isinstance(x, dict):
            on_device(device, *x.values())
        elif isinstance(x, (tuple, list)):
            on_device(device, *x)


def finite(*xs):
    import torch
    on_device(xs[0].device, *xs)
    require(torch.stack([torch.isfinite(x).all() for x in xs]).all(), "nonfinite operand")
