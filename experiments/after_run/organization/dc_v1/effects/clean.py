"""Independent, dense Dolma forward. Right padding, arbitrary compiled score/use sites."""
import torch as t
from torch.nn import functional as F

from .guard import on_device, require, Unsupported
from .scores import indices, labels, read


def radius(x):
    return (x.square().mean(-1, keepdim=True) + 1e-6).sqrt()


def normalize(x):
    return x * t.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)


def rows(x, pos):
    return x[t.arange(len(x), device=x.device), pos]


def check(state, bank):
    w = state["weights"]
    ids, valid, score = bank["ids"], bank["valid"], bank["score"]
    on_device(ids.device, state, bank)
    require(not t.backends.cuda.matmul.allow_tf32 and not t.is_autocast_enabled(), "FP32 policy")
    require(state["architecture"] == "dolma-swiglu-rope-v1", "architecture")
    require(all(v.dtype == t.float32 for v in w.values()), "explicit FP32 weights required")
    width = w["wte.weight"].shape[1]
    require(state["layers"] > 0 and state["heads"] > 0 and
            width % (2*state["heads"]) == 0, "head layout")
    require(ids.ndim == 2 and valid.dtype == t.bool and ids.shape == valid.shape
            and score.shape == (len(ids),), "compiled bank")
    require(valid[:, 0].all() and not (valid[:, 1:] & ~valid[:, :-1]).any(), "right padding")
    indices(ids, len(w["wte.weight"]))
    for pos in (score, *bank["sites"].values()):
        require(pos.shape == score.shape, "site length")
        indices(pos, ids.shape[1])
        require(rows(valid, pos).all(), "site in padding")
    require(len(labels(bank)) == len(ids), "answer rows")
    indices(labels(bank), len(w["ff_out.weight"]))
    if bank.get("natural"):
        require(bank.get("successor") is not None and bank.get("successor_receipt"),
                "authentic successor missing")


def rotate(x, phase):
    a, b = x.chunk(2, -1)
    return x * phase.cos() + t.cat((-b, a), -1) * phase.sin()


def block(state, layer, x, bank, hook):
    def weight(name):
        return state["weights"][f"blocks.{layer}.{name}.weight"]

    n, length, width = x.shape
    heads, d = state["heads"], width // state["heads"]
    pos = t.arange(length, device=x.device)
    freq = 1. / (10000 ** (t.arange(0, d, 2, device=x.device, dtype=x.dtype) / d))
    phase = t.outer(pos.to(x.dtype), freq).repeat(1, 2)
    raw = F.linear(normalize(x) * weight("attn_norm"), weight("att_proj"))
    q, k, v = [y.reshape(n, length, heads, d) for y in raw.chunk(3, -1)]
    q, k = [rotate(y.transpose(1, 2), phase).transpose(1, 2) for y in (q, k)]
    k = hook(layer, "key", k)
    v = hook(layer, "value", v)
    dots = q.transpose(1, 2) @ k.transpose(1, 2).transpose(-1, -2)
    permitted = (pos[:, None] >= pos) & bank["valid"][:, None, None, :]
    routing = (dots / d**0.5).masked_fill(~permitted, -t.inf).softmax(-1)
    routing = hook(layer, "routing", routing.transpose(1, 2)).transpose(1, 2)
    require(((routing >= 0) & (permitted | (routing == 0))).all() and
            ((routing.sum(-1)-1).abs() < 1e-5).all(), "noncausal or unnormalized routing")
    att = hook(layer, "head", (routing @ v.transpose(1, 2)).transpose(1, 2))
    inc = hook(layer, "attention", F.linear(att.reshape_as(x), weight("attn_out")))
    h = hook(layer, "mlp_input", x + inc)
    source = hook(layer, "reader", normalize(h) * weight("ff_norm"))
    up, gate = F.linear(source, weight("ff_proj")).chunk(2, dim=-1)
    product = hook(layer, "product", F.silu(hook(layer, "gate", gate)) * hook(layer, "up", up))
    mlp = hook(layer, "mlp", F.linear(product, weight("ff_out")))
    # Preserve the native FP32 addition order unless explicitly clamping a block.
    out = h + mlp
    increment = out - x
    edited = hook(layer, "increment", increment)
    if edited is not increment:
        # Reconstruct only touched entries. A subtract/add round trip on other
        # positions can otherwise contaminate a tiny early-use contrast.
        out = t.where(edited == increment, out, x + edited)
    return hook(layer, "boundary", out)


def unchanged(layer, port, value):
    return value


def project(state, h, fixed_radius=None):
    w = state["weights"]
    y = normalize(h) if fixed_radius is None else h / fixed_radius
    return F.linear(y * w["ln_f.weight"], w["ff_out.weight"])


def suffix(state, bank, x, start, hook=unchanged):
    require(0 <= start <= state["layers"], "suffix layer")
    for layer in range(start, state["layers"]):
        x = block(state, layer, x, bank, hook)
    h = rows(x, bank["score"])
    return dict(hidden=h, logits=project(state, h))


def forward(state, bank, hook=unchanged, capture=()):
    check(state, bank)
    trace = {}

    def record(layer, port, value):
        new = hook(layer, port, value)
        if (layer, port) in capture:
            trace[layer, port] = new
        return new

    x = state["weights"]["wte.weight"][bank["ids"]]
    out = suffix(state, bank, x, 0, record)
    require(len(trace) == len(set(capture)), "absent capture port")
    return {**out, "trace": trace}


def summarize(out, bank, full=False):
    return read(out["logits"], labels(bank), bank.get("successor"), full)


def probe_values(result, bank, probes):
    selected = {}
    for p in probes:
        require(p["id"] not in selected, "duplicate probe")
        x = rows(result["trace"][p["layer"], p["port"]], bank["sites"][p["site"]])
        if "index" in p:
            require(0 <= p["index"] < x.shape[1], "absent address")
            x = x[:, p["index"]]
        selected[p["id"]] = x
    return selected


def score(state, bank, *, full=False, probes=()):
    """One clean load for all compiled sites. Never retain a cross-call cache."""
    if not all(0 <= p["layer"] < state["layers"] for p in probes):
        raise Unsupported("absent layer")
    result = forward(state, bank, capture=[(p["layer"], p["port"]) for p in probes])
    return dict(clean=summarize(result, bank, full), probes=probe_values(result, bank, probes),
                scope="intact", direction="higher logp helps")
