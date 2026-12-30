"""Single native SwiGLU use intervention. No parameter-wide backward hooks."""
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass

from .restore import cuda, require

INTACT = (1, 1, 1, 1, 1)
CUT = (1, 0, 1, 1, 1)
DELETE = (0, 0, 0, 0, 0)


@dataclass(frozen=True)
class Selection:
    block: int
    unit: int
    mask: object
    epsilon: float

    def __post_init__(self):
        import torch
        cuda(self.mask)
        require(self.mask.dtype == torch.bool and self.mask.ndim == 2 and self.epsilon > 0,
                "use mask or epsilon")


def autodiff(x, gate, up, writer, gain, g, eps):
    """Independent differentiable, isolated full-precision port for 06's gold fixture."""
    import torch
    cuda(x, gate, up, writer, gain, g)
    with torch.enable_grad(), torch.autocast("cuda", enabled=False):
        x, gate, up, writer, gain = [v.detach().double().requires_grad_()
                                     for v in (x, gate, up, writer, gain)]
        r = (x.square().mean(-1, keepdim=True) + eps).sqrt()
        z = gain * x / r
        a, c = (z * gate).sum(-1), (z * up).sum(-1)
        s = torch.nn.functional.silu(a) * c
        y = s[..., None] * writer
        u, dg, du, dv, dn, b = torch.autograd.grad(
            y, (x, gate, up, writer, gain, s), g.detach().double())
    return dict(b=b, u=u, gate=dg, up=du, writer=dv, gain=dn, a=a.detach(), c=c.detach(),
                s=s.detach(), rms=r.detach(), signed=-s.detach() * b)


def attenuate(tensor, column, mask, scale):
    out = tensor.clone()
    out[..., column] = tensor[..., column].masked_fill(mask, 0) if scale == 0 else (
        tensor[..., column] * (1 - mask.to(tensor.dtype) * (1 - scale)))
    return out


def projected(u, mode, basis):
    """Project individual VJPs. Basis is fitted before the reveal, d by rank."""
    import torch
    cuda(u, basis)
    q = basis.double()
    require(q.ndim == 2 and q.shape[0] == u.shape[-1] and 0 < q.shape[1] < q.shape[0]
            and torch.allclose(q.T @ q, torch.eye(q.shape[1], device=q.device, dtype=q.dtype),
                               atol=1e-6, rtol=0), "projection basis")
    p = (u.double() @ q) @ q.T
    if mode == "complement":
        p = u.double() - p
    elif mode == "reverse":
        p = -p
    elif mode == "rotated":
        target = u.double().norm(dim=-1, keepdim=True)
        length = p.norm(dim=-1, keepdim=True)
        require(((target == 0) | (length > 0)).all(), "cannot match rotated dose")
        p = p * target / length.masked_fill(length == 0, 1)
    else:
        require(mode in ("predicted", "wrong", "delayed"), "unknown projection")
    return p.to(u.dtype)


def route_flags(flags, dose):
    from decimal import Decimal
    require(len(flags) == 5 and all(type(v) is int and v in (0, 1) for v in flags),
            "F U G V N")
    d = Decimal(dose)
    require(d.is_finite() and 0 <= d <= 1, "route dose")
    return tuple(1 - float(d) * (1 - flag) for flag in flags)


def _vjp(y, x, cotangent):
    import torch
    return torch.autograd.grad(y, x, cotangent, retain_graph=True)[0]


def _selected(dp, j, width, mask):
    out = dp.new_zeros(dp.shape)
    for col in (j, width + j):
        out[..., col] = dp[..., col].masked_fill(~mask, 0)
    return out


def _edited_backward(ctx, g):
    """Differentiate the actual saved local graph repeatedly, stopping at each port."""
    import torch
    j, width, mask = ctx["j"], ctx["width"], ctx["mask"]
    f, u, readers, v, n = ctx["flags"]
    z, x, pair, s = (ctx[k] for k in ("z", "x", "pair", "s"))
    w, writer, gain = ctx["params"]
    # Distinct leaf for the possibly suppressed write. b always comes from this arm.
    b = _vjp(ctx["y"], ctx["forward_s"], g)
    dp = _vjp(s, pair, b)
    ctx["g"], ctx["b"] = g.detach(), b[..., j].detach().clone()
    ctx["dp"] = dp[..., [j, j + width]].detach()
    if f == v:
        dwriter = _vjp(ctx["y"], writer, g)
    else:
        # Only the weight derivative uses V-scaled products. Keep the BF16 GEMM.
        sv = attenuate(s.detach(), j, mask, v)
        dwriter = (g.flatten(0, -2).T @ sv.to(g.dtype).flatten(0, -2)).to(writer.dtype)
    local = dp
    for column, scale in zip((j, j + width), ctx.get("split") or (readers, readers)):
        if scale != 1:
            local = attenuate(local, column, mask, scale)
    dw = _vjp(pair, w, local)

    def through_norm(scale):
        source = dp
        if scale != 1:
            for column in (j, j + width):
                source = attenuate(source, column, mask, scale)
        return _vjp(pair, z, source)

    dz = through_norm(u)
    dx = _vjp(z, x, dz)
    dn = _vjp(z, gain, dz if n == u else through_norm(n))
    # Preserve every nonselected route and the residual skip outside this Function.
    selected = _vjp(pair, z, _selected(dp, j, width, mask))
    message = _vjp(z, x, selected)
    ctx["sent"] = message.detach()
    if ctx["projection"] is not None:
        require(u == 0, "projection must replace a cut")
        dx = dx + projected(message, *ctx["projection"])
    if ctx["replacement"] is not None:
        replacement = ctx["replacement"]
        cuda(replacement)
        require(u == 0 and replacement.shape == dx.shape and replacement.dtype == dx.dtype
                and not replacement[~mask].any(), "unscoped replacement")
        dx = dx + replacement
    return dx, dw, dwriter, dn


def _bridge(ctx, original_x):
    import torch

    class Edge(torch.autograd.Function):
        @staticmethod
        def forward(inner, x, readers, writer, gain):
            inner.local = ctx
            return ctx["y"].detach()

        @staticmethod
        def backward(inner, g):
            return _edited_backward(inner.local, g)

    return Edge.apply(original_x, *ctx["params"])


@contextmanager
def installed(block, selection, flags=INTACT, dose="1", *, force=False, projection=None,
              replacement=None, split=None):
    """Native forward hooks for one block. One independent local graph per microbatch."""
    import torch
    factors = route_flags(flags, dose)
    edited = force or factors != INTACT or projection is not None or replacement is not None or split
    j = selection.unit
    width = block.ff_out.weight.shape[1]
    require(0 <= j < width and block.ff_proj.weight.shape[0] == 2 * width
            and block.ff_proj.bias is None and block.ff_out.bias is None, "SwiGLU topology")
    if split:
        require(len(split) == 2 and all(x in (0, 1) for x in split), "up/gate split")
    contexts = []
    offset = 0

    def entering(module, args):
        nonlocal offset
        x, = args
        cuda(x)
        rows = slice(offset, offset + x.shape[0])
        mask = selection.mask[rows]
        require(mask.shape == x.shape[:2] and x.requires_grad, "residual site alignment")
        params = (block.ff_proj.weight, block.ff_out.weight, block.ff_norm.weight)
        ctx = dict(j=j, width=width, mask=mask, params=params, original=x,
                   x=x.detach().requires_grad_() if edited else x, flags=factors,
                   projection=projection, split=split, epsilon=selection.epsilon,
                   replacement=None if replacement is None else replacement[rows])
        contexts.append(ctx)
        offset += x.shape[0]
        return (ctx["x"],)

    def readers(module, args, out):
        ctx = contexts[-1]
        ctx.update(z=args[0], pair=out)
        if not edited:
            def observe(dp):
                ctx["dp"] = dp[..., [j, width + j]].detach()
            out.register_hook(observe)

    def product(module, args, out):
        ctx = contexts[-1]
        ctx["s"] = out
        if not edited:
            def observe(b):
                ctx["b"] = b[..., j].detach().clone()
            out.register_hook(observe)
            return None
        sf = out.detach()
        if factors[0] != 1:
            sf = attenuate(sf, j, ctx["mask"], factors[0])
        ctx["forward_s"] = sf.requires_grad_()
        return sf

    def writing(module, args, out):
        ctx = contexts[-1]
        if not edited:
            def observe(g):
                ctx["g"] = g.detach()
            out.register_hook(observe)
            return None
        ctx["y"] = out
        return _bridge(ctx, ctx.pop("original"))

    with ExitStack() as stack:
        stack.callback(block.ff_norm.register_forward_pre_hook(entering).remove)
        stack.callback(block.ff_proj.register_forward_hook(readers).remove)
        stack.callback(block.act.register_forward_hook(product).remove)
        stack.callback(block.ff_out.register_forward_hook(writing).remove)
        yield contexts
        require(offset == selection.mask.shape[0] and all("dp" in c for c in contexts),
                "missing or recomputed microbatch")


def evidence(ctx):
    """Materialize scalar per-use diagnostics and summed local products before Adam."""
    import torch
    j, w, mask = ctx["j"], ctx["width"], ctx["mask"]
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        p, d, gain = ctx["params"]
        x, z = ctx["x"].detach(), ctx["z"].detach()
        b, g = ctx["b"], ctx["g"]
        s = ctx["s"][..., j].detach()
        c, a = ctx["pair"].detach()[..., [j, w + j]].unbind(-1)
        dc, da = ctx["dp"].unbind(-1)
        r = (x.double().square().mean(-1, keepdim=True) + ctx["epsilon"]).sqrt()
        q = dc.double()[..., None] * p[j].to(dc.dtype).double()
        q += da.double()[..., None] * p[w + j].to(da.dtype).double()
        normal = q * gain.double()
        u = (normal - x.double() * (x.double() * normal).mean(-1, keepdim=True)
             / r.square()) / r
        selected = mask[..., None]
        local = dict(up=(dc[..., None].double() * z.to(dc.dtype).double() * selected).sum((0, 1)),
                     gate=(da[..., None].double() * z.to(da.dtype).double() * selected).sum((0, 1)),
                     writer=(s[..., None].double() * g.double() * selected).sum((0, 1)),
                     gain=(q * x.double() / r * selected).sum((0, 1)))
        return dict(mask=mask, a=a, c=c, s=s, b=b, u=u, actual_u=ctx.get("sent"),
                    signed=-s.double() * b.double(), rms=r.squeeze(-1), local=local,
                    flags=ctx["flags"], units="fused CE / global token denominator",
                    surrogate=ctx["flags"][0] != 1 and any(ctx["flags"][1:]))


def gold(ctx, indices):
    """Return small sampled independent exact-real VJPs and observed native operands."""
    import torch
    cuda(indices)
    j, w = ctx["j"], ctx["width"]
    p, d, gain = ctx["params"]
    require(indices.ndim == 2 and indices.shape[1] == 2 and indices.shape[0] > 0
            and indices.dtype == torch.long and (indices >= 0).all(), "audit sites")
    idx = tuple(indices.T.unbind())
    inputs = dict(x=ctx["x"][idx].detach(), gate=p[w+j].detach(), up=p[j].detach(),
                  writer=d[:, j].detach(), gain=gain.detach(), g=ctx["g"][idx],
                  eps=ctx["epsilon"])
    ref = autodiff(**inputs)
    oracle = dict(x=inputs["x"], gain=inputs["gain"], wg=inputs["gate"][None],
                  wu=inputs["up"][None], gate=ref["a"][:, None], up=ref["c"][:, None],
                  b=ref["b"][:, None], g=inputs["g"], eps=inputs["eps"])
    return dict(inputs=inputs, oracle=oracle, autodiff=ref, indices=indices,
                native_b=ctx["b"][idx], native_dp=ctx["dp"][idx])


def compare_oracle(ref, analytic):
    """06 returns unsummed [site, 1, d] vectors. Check every local destination."""
    import torch
    for key in ("u", "gate", "up", "writer", "gain"):
        raw = analytic["u" if key == "u" else key + "_grad"]
        cuda(raw)
        require(raw.dtype == torch.float64 and raw.shape == (len(ref["b"]), 1, ref["u"].shape[-1]),
                "analytic VJP geometry")
        value = raw[:, 0] if key == "u" else raw[:, 0].sum(0)
        require(torch.allclose(value, ref[key], rtol=1e-9, atol=1e-12), "VJP mismatch " + key)

