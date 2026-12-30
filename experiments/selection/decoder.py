"""Explicit release adapters, final-predictor interventions and native signals."""

import math

import torch
import torch.nn.functional as F

from manifest import read, require
from runtime import D, fetch, finite, idx, tensor_id


class Model:
    def __init__(self, root, asset):
        r = asset["row"]
        self.name = r["model"]
        self.kind = r["architecture"]
        c = read(root / "config.json")
        self.L = int(r["layers"])
        self.H = int(r["query_heads_per_layer"])
        self.U = int(r["mlp_per_layer"])
        self.W = c.get("d_model", c.get("hidden_size", c.get("n_embd")))
        self.d = self.W // self.H
        self.K = (
            c.get("num_key_value_heads", c.get("n_kv", c.get("n_kv_heads"))) or self.H
        )
        self.eps = c.get(
            "rms_norm_eps", c.get("layer_norm_eps", c.get("layer_norm_epsilon", 1e-6))
        )
        self.rot = int(self.d * c.get("rotary_pct", 1))
        self.theta = c.get("rope_parameters", {}).get(
            "rope_theta", c.get("rope_theta", c.get("rotary_emb_base", 10000))
        )
        self.parallel = c.get("use_parallel_residual", False)
        self.layernorm = self.kind in ("gpt_neox", "gpt2")
        self.V = c.get("embedding_size", c["vocab_size"])
        filename = r["file"]
        from cuda_archive import load

        reader = load if self.kind == "gpt2" else fetch
        self.raw = raw = reader(root / filename, asset["files"][filename])
        if self.kind in ("gpt2", "gpt_neox"):
            print(
                "layout",
                self.name,
                len(raw),
                self.eps,
                self.parallel,
                self.rot,
                str(raw[next(iter(raw))].dtype),
            )
        used = set()

        def take(name, *shape):
            k = name
            if k not in raw and "model." + name in raw:
                k = "model." + name
            require(
                k in raw
                and tuple(raw[k].shape) == shape
                and raw[k].is_floating_point(),
                f"shape/key {name} {shape}",
            )
            used.add(k)
            return raw[k].double() if self.name == "pythia70" else raw[k].float()

        w, u, d = self.W, self.U, self.d
        self.blocks = []
        family = self.kind
        emb, out, norm = {
            "hf_olmo": (
                "transformer.wte.weight",
                "transformer.ff_out.weight",
                "transformer.ln_f",
            ),
            "mojolearn": ("embed", "lm_head", None),
            "gpt_neox": (
                "gpt_neox.embed_in.weight",
                "embed_out.weight",
                "gpt_neox.final_layer_norm",
            ),
            "gpt2": ("transformer.wte.weight", "lm_head.weight", "transformer.ln_f"),
            "qwen3": ("model.embed_tokens.weight", "lm_head.weight", "model.norm"),
        }[family]
        self.E = take(emb, self.V, w)
        tied = c.get("tie_word_embeddings", c.get("weight_tying", False))
        self.O = (
            take(out, self.V, w)
            if out in raw or "model." + out in raw or not tied
            else self.E
        )
        if tied:
            require(torch.equal(self.E, self.O), "untied export")
        self.final = None if not norm else take(norm + ".weight", w)
        self.fb = take(norm + ".bias", w) if self.layernorm else None
        self.pos = (
            take("transformer.wpe.weight", c["n_positions"], w)
            if family == "gpt2"
            else None
        )
        for i in range(self.L):
            b = {}
            prefix = {
                "hf_olmo": f"transformer.blocks.{i}.",
                "mojolearn": f"block{i}.",
                "gpt_neox": f"gpt_neox.layers.{i}.",
                "gpt2": f"transformer.h.{i}.",
                "qwen3": f"model.layers.{i}.",
            }[family]

            def grab(key, *shape, prefix=prefix):
                return take(prefix + key, *shape)

            if self.layernorm:
                for k, name in zip(
                    ("a", "f"),
                    ("ln_1", "ln_2")
                    if family == "gpt2"
                    else ("input_layernorm", "post_attention_layernorm"),
                ):
                    b[k] = grab(name + ".weight", w)
                    b[k + "b"] = grab(name + ".bias", w)
                names = (
                    ("attn.c_attn", "attn.c_proj", "mlp.c_fc", "mlp.c_proj")
                    if family == "gpt2"
                    else (
                        "attention.query_key_value",
                        "attention.dense",
                        "mlp.dense_h_to_4h",
                        "mlp.dense_4h_to_h",
                    )
                )
                for key, name, x, y in zip(
                    ("qkv", "o", "up", "down"), names, (w, w, w, u), (3 * w, w, u, w)
                ):
                    b[key] = (
                        grab(name + ".weight", x, y).T
                        if family == "gpt2"
                        else grab(name + ".weight", y, x)
                    )
                    b[key + "b"] = grab(name + ".bias", y)
                for k in (
                    "attn.bias",
                    "attn.masked_bias",
                    "attention.bias",
                    "attention.masked_bias",
                    "attention.rotary_emb.inv_freq",
                ):
                    if prefix + k in raw:
                        buf = raw[prefix + k]
                        if k.endswith("inv_freq"):
                            require(buf.numel() == self.rot // 2, "rotary buffer")
                        elif "masked_bias" in k:
                            require(buf.numel() == 1, "mask bias")
                        else:
                            require(
                                buf.ndim == 4
                                and buf.shape[-1] == buf.shape[-2]
                                and bool(
                                    (
                                        buf[0, 0, :128, :128].bool()
                                        == torch.ones(
                                            (128, 128), device=D, dtype=torch.bool
                                        ).tril()
                                    ).all()
                                ),
                                "causal mask",
                            )
                        used.add(prefix + k)
            elif family == "hf_olmo":
                for k, name, shape in zip(
                    ("a", "f", "qkv", "o", "ug", "down"),
                    (
                        "attn_norm",
                        "ff_norm",
                        "att_proj",
                        "attn_out",
                        "ff_proj",
                        "ff_out",
                    ),
                    ((w,), (w,), (3 * w, w), (w, w), (2 * u, w), (w, u)),
                ):
                    b[k] = grab(name + ".weight", *shape)
            else:
                mojo = family == "mojolearn"
                for k, n, m, shape in [
                    ("a", "norm1_w", "input_layernorm.weight", (w,)),
                    ("f", "norm2_w", "post_attention_layernorm.weight", (w,)),
                    ("q", "w_q", "self_attn.q_proj.weight", (w, w)),
                    ("k", "w_k", "self_attn.k_proj.weight", (self.K * d, w)),
                    ("v", "w_v", "self_attn.v_proj.weight", (self.K * d, w)),
                    ("o", "w_o", "self_attn.o_proj.weight", (w, w)),
                    ("gate", "w_gate", "mlp.gate_proj.weight", (u, w)),
                    ("up", "w_up", "mlp.up_proj.weight", (u, w)),
                    ("down", "w_down", "mlp.down_proj.weight", (w, u)),
                ]:
                    b[k] = grab(n if mojo else m, *shape)
                if not mojo:
                    for k in "qk":
                        b[k + "n"] = grab("self_attn." + k + "_norm.weight", d)
            self.blocks.append(b)
        require(set(raw) == used, f"unknown tensors {set(raw) - used}")
        finite(self.E, self.O, *(t for b in self.blocks for t in b.values()))
        self.before = self.checksum()

    def checksum(self):
        flat = {f"{i}.{k}": v for i, b in enumerate(self.blocks) for k, v in b.items()}
        return tensor_id(
            flat | {k: v for k, v in vars(self).items() if torch.is_tensor(v)}
        )

    def norm(self, x, w, b=None):
        if b is not None:
            return F.layer_norm(x, (x.size(-1),), w, b, self.eps)
        return x * (x.square().mean(-1, True) + self.eps).rsqrt() * w

    def rope(self, x, pos):
        if self.pos is not None:
            return x
        n = self.rot // 2
        phase = (
            pos.to(x.dtype)[..., None] * (self.theta ** (-idx(n).to(x.dtype) / n))
        )[:, None].repeat(1, 1, 1, 2)
        z = x[..., : 2 * n]
        return torch.cat(
            (
                z * phase.cos()
                + torch.cat((-z[..., n:], z[..., :n]), -1) * phase.sin(),
                x[..., 2 * n :],
            ),
            -1,
        )

    def __call__(
        self,
        ids,
        mask,
        edits=None,
        *,
        capture=False,
        grad=False,
        reader=None,
        cache=None,
        save=None,
    ):
        """Edits map (route,layer,index) to a gate float or a fixed donor tensor."""
        B, T = ids.shape
        row = idx(B)
        last = T - 1 - mask.flip(1).long().argmax(1)
        pos = (mask.long().cumsum(1) - 1).clamp_min(0)
        causal = (idx(T)[:, None] >= idx(T)[None, :])[None, None] & mask[
            :, None, None, :
        ]
        # Padded rows attend only to themselves. Real queries never see padded keys.
        causal = causal | (
            ~mask[:, None, :, None] & torch.eye(T, device=D, dtype=torch.bool)
        )
        x = self.E[ids]
        if self.pos is not None:
            x = x + self.pos[pos]
        if grad:
            x.requires_grad_()
        start = 0
        if cache is not None:
            start, x = cache
        observed = {"head": [], "unit": []}
        applied = []

        def tap(z, route, i):
            sites = [k for k in (edits or {}) if k[:2] == (route, i)]
            if not (capture or grad or sites):
                return z
            a = z[row, last].reshape(B, -1, self.d if route == "head" else 1)
            if capture or grad:
                observed[route].append(a)
            if grad or sites:
                patch = a.clone()
                for key in sites:
                    j = key[2]
                    v = edits[key]
                    require(0 <= j < a.size(1), "site")
                    patch[:, j] = v if torch.is_tensor(v) else a[:, j] * v
                    applied.append(key)
                z = z.clone()
                z[row, last] = patch.flatten(1)
            return z

        for i in range(start, self.L):
            if save is not None:
                save[i] = x.detach()
            b = self.blocks[i]
            y = self.norm(x, b["a"], b.get("ab"))
            if "qkv" in b:
                qkv = F.linear(y, b["qkv"], b.get("qkvb"))
                if self.kind == "gpt_neox":
                    qkv = (
                        qkv.view(B, T, self.H, 3, self.d)
                        .transpose(2, 3)
                        .reshape(B, T, -1)
                    )
                q, k, v = qkv.chunk(3, -1)
            else:
                q, k, v = (F.linear(y, b[z]) for z in "qkv")
            q, k, v = [z.view(B, T, -1, self.d).transpose(1, 2) for z in (q, k, v)]
            if "qn" in b:
                q, k = self.norm(q, b["qn"]), self.norm(k, b["kn"])
            q, k = self.rope(q, pos), self.rope(k, pos)
            k, v = [z.repeat_interleave(self.H // self.K, 1) for z in (k, v)]
            att = (
                ((q @ k.transpose(-1, -2)) / math.sqrt(self.d))
                .masked_fill(~causal, -torch.inf)
                .softmax(-1)
            )
            z = (att @ v).transpose(1, 2).reshape(B, T, self.W)
            if reader is not None and i == reader[0]:
                j = reader[1]
                observed["reader"] = (
                    x[row, last],
                    k[:, j],
                    v[:, j],
                    pos[row, last],
                    mask,
                    att[row, j, last, 0],
                    z[row, last].view(B, self.H, self.d)[:, j],
                )
            z = tap(z, "head", i)
            a = F.linear(z, b["o"], b.get("ob"))
            h = x + a
            y = self.norm(x if self.parallel else h, b["f"], b.get("fb"))
            if self.layernorm:
                p = F.gelu(F.linear(y, b["up"], b["upb"]))
            else:
                if "ug" in b:
                    up, gate = F.linear(y, b["ug"]).chunk(2, -1)
                else:
                    up, gate = F.linear(y, b["up"]), F.linear(y, b["gate"])
                p = F.silu(gate) * up
            p = tap(p, "unit", i)
            f = F.linear(p, b["down"], b.get("downb"))
            x = x + (a + f) if self.parallel else h + f
        require(set(applied) == set(edits or {}), "unapplied edit")
        end = x[row, last]
        observed["end"] = end
        logits = F.linear(
            self.norm(end, self.final, self.fb) if self.final is not None else end,
            self.O,
        )
        return logits, observed


def writes(m, r, i, z):
    b = m.blocks[i]
    if r == "head":
        return torch.einsum("bhd,whd->bhw", z, b["o"].view(m.W, m.H, m.d)).norm(dim=-1)
    return z.squeeze(-1).abs() * b["down"].norm(dim=0)
