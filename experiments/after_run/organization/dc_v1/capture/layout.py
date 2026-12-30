"""Versioned read specification. No torch import, data access or model construction."""
from copy import deepcopy
import hashlib
import json
import math
import re


class Invalid(ValueError):
    """A broken evidence, numerical or ownership invariant."""


class Unsupported(RuntimeError):
    """A scientific operand or provider is unavailable."""


def require(ok, why):
    if not ok:
        raise Invalid(why)


def digest(value):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                     allow_nan=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def pin(value):
    return isinstance(value, str) and bool(re.fullmatch("[a-f0-9]{64}", value))


# Public architecture references only. A runtime and a training lineage are separate pins.
MODELS = {
    "reference60": (16, 384, 96, 29052, "a709a19c680256968eeca8e87b480f3ef29412f8"),
    "90M": (16, 528, 160, 29901, "cd8df3a29d8663297ba7b1afb82b77ec07eff5f2"),
    "150M": (12, 768, 192, 38157, "e5bb0c43737efafbaf93bfd3c71a75765c9240fb"),
}
BYTES = dict(f32=4, bf16=2, f64=8, i32=4, u32=4, i64=8, bool8=1, u8=1)
SLICE = ("grad", "theta", "movement", "alignment", "moment1", "moment2")
DIAG = ("sum0 sum1 contribution0 contribution1 clip_limit preclip coefficient q "
        "G1 increment cross cosine ratio theta delta alignment m v residual G_delta "
        "theta_delta post worst decay beta1 beta2 epsilon min_step max_step max_G "
        "max_delta lr loss_scale denominator").split()
ALIGN = 256


def topology(model):
    """Expected *set*. Serialization preserves the attested trainer order."""
    L, d, r, end, revision = MODELS[model]
    dims = dict(layers=L, width=d, product=4*d, rows=r, length=2048, end=end,
                heads=12, head_width=d//12, vocab=50304, activation="up,silu(gate)",
                norm="rms", epsilon=1e-6, rotary="split-half", base=10000,
                attention="causal/rsqrt(head_width)", bias=False, tied=False)
    weights = {"wte.weight": [dims["vocab"], d], "ln_f.weight": [d],
               "ff_out.weight": [dims["vocab"], d]}
    for i in range(L):
        for n, size in dict(attn_norm=[d], ff_norm=[d], att_proj=[3*d, d],
                            attn_out=[d, d], ff_proj=[8*d, d], ff_out=[d, 4*d]).items():
            weights[f"blocks.{i}.{n}.weight"] = size
    return revision, dims, weights


def checked(s):
    require(s["v"] == 4 and s["model"] in MODELS, "format/model")
    revision, dims, weights = topology(s["model"])
    require(s["revision"] == revision and digest(s["dims"]) == digest(dims), "revision topology")
    for key in ("implementation", "runtime", "tokenizer", "bank", "order", "selection",
                "schedule", "numeric", "initialization", "eligibility", "optimizer_order"):
        require(pin(s[key]), "missing pin " + key)
    expected = {n: [shape, "f32"] for n, shape in weights.items()}
    actual = {n: [shape, dt] for n, shape, dt in s["parameters"]}
    require(len(actual) == len(s["parameters"]) and digest(actual) == digest(expected),
            "parameter roster")
    require(len({n for n, _, _ in s["buffers"]}) == len(s["buffers"]), "buffer roster")
    opt = s["optimizer"]
    require(opt["name"] == "AdamW" and opt["groups"] == 1 and opt["clip"] > 0
            and opt["eps"] > 0 and opt["decay"] >= 0 and opt["loss_scale"] > 0
            and 0 < opt["beta1"] < 1 and 0 < opt["beta2"] < 1
            and opt["denominator"] == dims["rows"]*dims["length"], "optimizer policy")
    m = s["micro"]
    require(type(m) is int and m > 0 and (dims["rows"]//2) % m == 0, "half crossing")
    require(s["recipe"] in ("core", "plus", "extended") and s["restart"] in (20, 80, 240)
            and s["engine"] in ("reference", "tiled", "fused"), "recipe")
    require(s["q30"] in (0, 32, 64) and (not s["q30"] or s["recipe"] == "extended")
            and type(s["credit"]) is bool and (not s["credit"] or s["recipe"] == "extended"),
            "extension")
    count = {"core": 0, "plus": 64, "extended": 160}[s["recipe"]]
    ids = s["readers"]
    require(len(ids) == len(set(ids)) == count and type(s["tokens"]) is int
            and 64 <= s["tokens"] <= dims["vocab"]
            and all(type(t) is int and 0 <= t < s["tokens"] for t in ids), "reader rows")
    require(len(set(s["sentinels"])) == len(s["sentinels"]) == (24 if count else 0)
            and all(type(i) is int and 0 <= i < 240 for i in s["sentinels"]), "sentinel slots")
    cohort = s["addresses"]
    require(len({(i, j) for i, j, _ in cohort}) == len(cohort) == (64 if count == 160 else 0)
            and all(type(i) is type(j) is int and 0 <= i < dims["layers"]
                    and 0 <= j < dims["product"] and label in (("stratified",) if k < 32 else
                    ("external", "fallback") if k < 48 else ("audit",))
                    for k, (i, j, label) in enumerate(cohort)), "address cohort")
    require(type(s["sample_seed"]) is int and 0 <= s["sample_seed"] < 2**60
            and math.isfinite(s["quiet"]) and s["quiet"] >= 0, "sampling policy")
    return dims


def tier(s, step):
    end = s["dims"]["end"]
    require(type(step) is int and 0 <= step <= end, "state index")
    if not step:
        return "native"
    if step == end or step % s["restart"] == 0:
        return "full"
    return "weights" if step % 20 == 0 else "observation"


def v3_read_spec(module, step, expected_schema):
    """Inject the frozen reader in its historical environment. Never install an override."""
    require(pin(expected_schema) and module.SCHEMA == expected_schema == digest(module.MAP)
            and module.MAP["version"] == 3 and module.END == MODELS["reference60"][3],
            "v3 schema")
    role = tier({"dims": {"end": module.END}, "restart": 240}, step)
    return dict(version=3, schema=expected_schema, fields=deepcopy(module.fields(step)),
                logical_bytes=module.extent(step), snapshot_bytes=module.SIZE[role],
                calendar="P5-v3-mac-20-240-r1", tier=role, sign_bit=17, index_bits=17)


class Table:
    def __init__(self, kind, phase, cadence):
        self.kind, self.phase, self.cadence = kind, phase, cadence
        self.fields, self.size = {}, 0

    def add(self, name, shape, unit, dtype="f32", *, phase=None, support="all",
            null=None, approx=False, source=None, denominator="1"):
        require(name not in self.fields and dtype in BYTES and shape
                and all(type(x) is int and x > 0 for x in shape), "field " + name)
        count = math.prod(shape)
        n = BYTES[dtype]*count
        self.fields[name] = dict(shape=list(shape), dtype=dtype, offset=self.size, bytes=n,
                                 count=count, phase=phase or self.phase, cadence=self.cadence,
                                 unit=unit, valid=support, null=null, approximate=approx,
                                 source=source or name, denominator=denominator)
        self.size += n

    def finish(self):
        # Contiguous wire, even for unaligned values. Decode via aligned byte copies.
        return dict(kind=self.kind, fields=self.fields, logical_bytes=self.size,
                    worst_transfer_bytes=self.size, alignment=ALIGN,
                    allocation_bytes=((self.size+ALIGN-1)//ALIGN)*ALIGN,
                    order="little endian C", access="validation-only" if self.kind in
                    ("credit", "carry") else "restricted")


def observation(s, d, step):
    L, w, n, r, t, h, v = (d[k] for k in ("layers", "width", "product", "rows",
                                         "length", "heads", "vocab"))
    tab = Table("observation", "post", "positive update" if step else "initialization")
    add = tab.add
    plus = s["recipe"] != "core"
    ext = s["recipe"] == "extended"
    add("N", (64,L,n), "natural product")
    add("stats", (3,L,n), "mean,square,positive", denominator="monitor weights")
    add("D", (128,L,n), "lexical,binding,placeholder product", support="D_valid")
    add("D_valid", (128,), "physical row supported", "bool8")
    add("scores", (128,4), "A,B,logsumexp,A-B logits", support="D_valid")
    add("C", (32,L,n), "copy product")
    add("edges", (32,L,h), "copy probability")
    add("Bedge", (32,L,h,2), "binding probabilities")
    add("key", (32,L,n), "binding key product")
    add("evidence", (8,2,L,n), "binding evidence product per quartet")
    add("H", (312,w), "normalized score rows then lexical exposure with gain")
    for group, size in (("copy",32), ("context",24)):
        add(group+"_summary", (2,L,3,n), "mean,absolute peak,positive fraction",
            denominator="valid half positions")
        add(group+"_margin", (size,), "logits")
    add("natural", (64,), "successor log probability in nats")
    add("edit_valid", (2,5), "copy,natural by arm", "bool8")
    add("copy_edit", (5,32), "margin logits", support="edit_valid[0]", null="zero")
    add("natural_edit", (5,64,2), "log probability nats,TV", support="edit_valid[1]", null="zero")
    if plus:
        add("readers", (len(s["readers"]),w), "vocabulary weight")
        add("gain", (w,), "final RMS gain")
        for f in ("gate", "up"):
            add("fixed_"+f, (24,L,n), "activation", "bf16", approx=True, source="FP32 rounded to BF16")
        add("fixed_x", (24,L,w), "pre-RMS residual")
        add("fixed_inv", (24,L), "inverse RMS")
    if ext:
        add("geometry", (64,3,3,w), "parameter,m1,m2 by gate,up,writer",
            support="parameters always, m1 and m2 only with moment_valid", null="zero")
        add("moment_valid", (64,3), "initialized by role", "bool8")
        add("new_product", (32,L,n), "query product")
        add("new_H", (32,w), "normalized query with gain")
        add("new_edges", (32,L,h,4), "probability", "bf16", support="key_valid", null="zero",
            approx=True, source="FP32 rounded to BF16")
        add("key_valid", (32,4), "present key", "bool8")
        add("key_alias", (32,4), "first equal key or -1", "i32", null=-1)
        add("readout", (32,8), "target,rival,logZ,logp,margin,entropy,answer mass,max other")
        add("top_ids", (32,32), "alternative token", "i32")
        add("top_logits", (32,32), "alternative logits")
        add("softmax_mask", (v,), "new and port vocabulary support", "bool8")
        add("port_valid", (2,), "paired arm available", "bool8")
        add("port_ids", (2,3), "natural row,arm,target id", "i64", support="port_valid", null=-1)
        add("port_logits", (2,2,v), "clean,edited logits", support="port_valid", null="zero")
        add("port_logZ", (2,2), "log partition", support="port_valid", null="zero")
        if s["q30"]:
            add("lexical_prefix", (s["q30"],L,n), "lexical score product")
            add("lexical_alias", (64,), "physical prefix slot", "i64")
    if not step:
        return tab.finish()
    tab.phase = "pre"
    add("tokens", (r,t), "packed token id", "i32")
    add("M", (r,t), "shifted predictor support", "bool8")
    add("CE", (r,t-1), "unreduced nats", support="M[:, :-1]", null="zero")
    add("rows", (r,3), "source row,start,packed ordinal", "i64")
    add("slots", (r,5), "position,eligible,selected,input,target", "i64", null=-1)
    add("F", (r,L,n), "signed product", support="slots.selected", null="0x7fc00000", source="BF16 widened")
    add("E", (r,L,n), "negative sum product times b in scaled nats",
        denominator="optimizer.denominator already applied", source="all positions, BF16 operands")
    add("counts", (2,2), "all positions,supervised", "i64")
    for name, unit in (("mean","activation"), ("positive","fraction"), ("A2","squared activation"),
                       ("peak","absolute activation"), ("arg","first half offset,bit31 sign"),
                       ("arg_valid","finite extremum")):
        add(name, (2,L,n), unit, {"arg":"u32","arg_valid":"bool8"}.get(name,"f32"),
            denominator="counts[:,0]" if name in ("A2","mean","positive") else "1",
            support="arg_valid" if name in ("arg","peak") else "all",
            null="zero" if name in ("arg","peak") else None)
        add("full_"+name, (L,n), unit.replace("half offset","batch offset"),
            {"arg":"u32","arg_valid":"bool8"}.get(name,"f32"),
            denominator="sum(counts[:,0])" if name in ("A2","mean","positive") else "1",
            support="full_arg_valid" if name in ("arg","peak") else "all",
            null="zero" if name in ("arg","peak") else None)
    if plus:
        add("uses", (24,10), "half,row,position,N,n,reservoir,input,target,F overlap,prior stratum", "i64", null=-1)
        add("use_valid", (24,), "permitted draw", "bool8")
        add("overlap", (24,24), "same valid use", "bool8")
        add("inclusion", (24,), "within-reservoir n/N", "f64", support="use_valid", null="zero")
        for name, size, dtype, unit in (
            ("gate", n, "bf16", "pre-SiLU"), ("up", n, "bf16", "up value"),
            ("product", n, "bf16", "actual signed product"), ("b", n, "f32", "incoming product cotangent BF16 widened"),
            ("x", w, "f32", "pre-RMS residual"), ("g", w, "f32", "post-add incoming cotangent")):
            add(name, (24,L,size), unit, dtype, support="use_valid", null="zero")
        add("inv", (24,L), "FP32 inverse RMS from entering x", support="use_valid", null="zero")
        add("estimates", (2,2,4,L,n), "reservoir,half by b2,u2,u dot g,quiet u2",
            support="draw_counts[...,1]>0", null="zero", denominator="weighted by N/n", approx=True)
        add("draw_counts", (2,2,2), "reservoir,half by eligible,drawn", "i64")
    if ext:
        add("B", (2,L,n), "sum b squared,all positions")
        add("A", (2,L,n), "sum absolute product times b,all positions")
    tab.phase = "transition"
    for name in SLICE:
        add(name, (3,L,n), "up,gate,writer " + ("cosine" if name=="alignment" else "L2"),
            support="positive norms" if name=="alignment" else "all",
            null="0x7fc00000" if name=="alignment" else None)
    add("diag", (len(DIAG),), "ordered diagnostics", "f64", support="diag_valid", null="zero", source=DIAG)
    add("diag_valid", (len(DIAG),), "diagnostic present", "bool8")
    add("param_flags", (len(s["parameters"]),), "grad,advanced,pre,post,moments bits 0..4", "u8")
    add("micro_loss", (r//s["micro"],2), "CE sum,divided contribution nats", "f32")
    return tab.finish()


def layout(spec, step, restart_bytes=0):
    """Use exact opaque restart bytes from 03, separately from tensor bodies."""
    s = deepcopy(spec)
    d = checked(s)
    role = tier(s, step)
    tables = [observation(s, d, step)]
    full = role in ("native", "full")
    require(type(restart_bytes) is int and (restart_bytes > 0 if full else restart_bytes == 0),
            "exact restart byte length")
    if role != "observation":
        t = Table("snapshot", "post", role)
        for n, shape, dtype in s["parameters"]:
            t.add("weight/"+n, shape, "parameter", dtype)
        for n, shape, dtype in s["buffers"]:
            t.add("buffer/"+n, shape or [1], "model buffer", dtype)
        if full:
            if step:
                for n, shape, dtype in s["parameters"]:
                    for moment in ("exp_avg","exp_avg_sq"):
                        t.add(moment+"/"+n, shape, "AdamW "+moment, dtype)
                t.add("steps", (len(s["parameters"]),), "per-parameter Adam step", "i64")
            t.add("resume", (restart_bytes,), "03 RNG,cursor,scheduler,scaler,numeric state and witness", "u8")
        tables.append(t.finish())
    if s["credit"]:
        m = 120+32
        if step:
            t = Table("credit", "adjacent", "positive update")
            t.add("cross", (m,4), "c00,c01,c10,c11 logits", "f64", support="edge", null="zero")
            t.add("allocation", (m,4), "A,B,D,J logits", "f64", support="edge", null="zero")
            t.add("error", (m,2), "contraction minus actual margin", "f64", support="edge", null="zero")
            t.add("edge", (m,), "consecutive observed pair", "bool8")
            tables.append(t.finish())
        if full:
            t = Table("carry", "post", role)
            for name in ("u","h"):
                t.add(name, (m,d["width"]), "oriented reader" if name=="u" else "normalized site", "f64")
            t.add("actual", (m,), "production margin", "f32")
            t.add("eligible", (m,), "fixed contract support", "bool8")
            tables.append(t.finish())
    payload = dict(v=4, spec=s, state=step, pre=step-1 if step else None, tier=role,
                   packets={t["kind"]: t for t in tables}, extremum="half-u32-sign31-v1",
                   reduction_axes=dict(half="row-major offset in statistical half",
                                       full="row-major offset in batch",
                                       signed="sum E by rows in each half or entire batch",
                                       energy="sum A or B by half for batch totals"),
                   total={k: sum(t[k] for t in tables) for k in
                          ("logical_bytes","worst_transfer_bytes","allocation_bytes")})
    return dict(payload, digest=digest(payload))

