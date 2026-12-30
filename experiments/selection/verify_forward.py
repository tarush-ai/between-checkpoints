"""Independent, full unpadded forward from raw release tensors. No production hooks."""

import torch
import torch.nn.attention
import torch.nn.functional as F

from manifest import require
from runtime import finite, idx, ten


def reference(m, ids, edit=None, double=False):
    n, t = ids.shape
    h, d = m.H, m.d
    w = m.raw
    kind = m.kind

    def r(k):
        return w[k if k in w else "model." + k].to(
            torch.float64 if double else torch.float32
        )

    def rms(z, a):
        return z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + m.eps) * a

    def ln(z, k):
        return F.layer_norm(z, (m.W,), r(k + ".weight"), r(k + ".bias"), m.eps)

    def rotate(z):
        if kind == "gpt2":
            return z
        size = m.rot
        phi = torch.outer(
            idx(t).to(z.dtype), 1 / (m.theta ** (idx(size // 2).to(z.dtype) * 2 / size))
        )
        a, b = z[..., :size].chunk(2, -1)
        return torch.cat(
            (
                a * phi.cos() - b * phi.sin(),
                b * phi.cos() + a * phi.sin(),
                z[..., size:],
            ),
            -1,
        )

    def mutate(z, route, depth, width):
        if edit and edit[:2] == (route, depth):
            begin = edit[2] * width
            z = z.clone()
            z[:, -1, begin : begin + width] = 0
        return z

    emb = {
        "gpt2": "transformer.wte.weight",
        "hf_olmo": "transformer.wte.weight",
        "mojolearn": "embed",
        "qwen3": "model.embed_tokens.weight",
        "gpt_neox": "gpt_neox.embed_in.weight",
    }
    x = r(emb[kind])[ids]
    if kind == "gpt2":
        x = x + r("transformer.wpe.weight")[:t]
    for i in range(m.L):
        pref = (
            {
                "hf_olmo": "transformer.blocks.",
                "gpt2": "transformer.h.",
                "gpt_neox": "gpt_neox.layers.",
                "qwen3": "model.layers.",
                "mojolearn": "block",
            }[kind]
            + str(i)
            + "."
        )

        def b(name, pref=pref):
            return r(pref + name)

        def affine(y, key, b=b):
            a = b(key + ".weight")
            return y @ (a if kind == "gpt2" else a.T) + b(key + ".bias")

        if kind == "gpt2":
            q, k, v = affine(ln(x, pref + "ln_1"), "attn.c_attn").chunk(3, -1)
        elif kind == "gpt_neox":
            q, k, v = (
                affine(ln(x, pref + "input_layernorm"), "attention.query_key_value")
                .view(n, t, h, 3 * d)
                .chunk(3, -1)
            )
        elif kind == "hf_olmo":
            q, k, v = (rms(x, b("attn_norm.weight")) @ b("att_proj.weight").T).chunk(
                3, -1
            )
        else:
            mo = kind == "mojolearn"
            y = rms(x, b("norm1_w" if mo else "input_layernorm.weight"))
            q, k, v = (
                y @ b("w_" + a if mo else "self_attn." + a + "_proj.weight").T
                for a in "qkv"
            )
        q, k, v = [z.reshape(n, t, -1, d).permute(0, 2, 1, 3) for z in (q, k, v)]
        if kind == "qwen3":
            q, k = (
                rms(q, b("self_attn.q_norm.weight")),
                rms(k, b("self_attn.k_norm.weight")),
            )
        mapping = idx(h) // (h // k.shape[1])
        with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            att = F.scaled_dot_product_attention(
                rotate(q), rotate(k)[:, mapping], v[:, mapping], is_causal=True
            )
        a = mutate(att.transpose(1, 2).reshape(n, t, -1), "head", i, d)
        if kind in ("gpt2", "gpt_neox"):
            neo = kind == "gpt_neox"
            attn = affine(a, "attention.dense" if neo else "attn.c_proj")
            y = ln(
                x if neo else x + attn,
                pref + ("post_attention_layernorm" if neo else "ln_2"),
            )
            g = F.gelu(affine(y, "mlp.dense_h_to_4h" if neo else "mlp.c_fc"))
            out = affine(
                mutate(g, "unit", i, 1), "mlp.dense_4h_to_h" if neo else "mlp.c_proj"
            )
            x = x + (out + attn) if neo else x + attn + out
        else:
            if kind == "hf_olmo":
                x = x + a @ b("attn_out.weight").T
                u, g = (rms(x, b("ff_norm.weight")) @ b("ff_proj.weight").T).chunk(
                    2, -1
                )
                down = b("ff_out.weight")
            else:
                x = x + a @ b("w_o" if mo else "self_attn.o_proj.weight").T
                y = rms(x, b("norm2_w" if mo else "post_attention_layernorm.weight"))
                u, g, down = (
                    b("w_" + z if mo else "mlp." + z + "_proj.weight")
                    for z in ("up", "gate", "down")
                )
                u, g = y @ u.T, y @ g.T
            x = x + mutate(u * F.silu(g), "unit", i, 1) @ down.T
    z = x[:, -1]
    if kind == "gpt2":
        return ln(z, "transformer.ln_f") @ r(emb[kind]).T
    if kind == "gpt_neox":
        return ln(z, "gpt_neox.final_layer_norm") @ r("embed_out.weight").T
    if kind == "mojolearn":
        return z @ r("lm_head").T
    if kind == "qwen3":
        return rms(z, r("model.norm.weight")) @ r(emb[kind]).T
    return rms(z, r("transformer.ln_f.weight")) @ r("transformer.ff_out.weight").T


def margin(y, c):
    return (y.gather(1, c) * ten([1.0, -1.0])).sum(1)


def qualify(m, batch):
    ids, mask, c = [x[:8] for x in batch]
    cache = {}
    y, _ = m(ids, mask, save=cache)
    errors = []

    def compare(z, ref, case):
        finite(z, ref)
        dif = torch.stack(
            [
                (z - ref).abs().max(),
                (z.log_softmax(1).gather(1, c) - ref.log_softmax(1).gather(1, c))
                .abs()
                .max(),
                (margin(z, c) - margin(ref, c)).abs().max(),
            ]
        )
        errors.append([case, *dif.tolist()])
        require(bool((dif <= 1e-4).all()), str(errors[-1]))

    def native(site=None):
        return torch.cat(
            [
                reference(m, row[valid][None], site, double=m.name == "pythia70")
                for row, valid in zip(ids, mask)
            ]
        )

    if m.kind == "gpt2":
        ref = torch.cat(
            [
                reference(m, row[valid][None], double=True)
                for row, valid in zip(ids, mask)
            ]
        )
        for kind, u in (("production", y), ("independent", native())):
            print(
                "FP64 diagnostic",
                m.name,
                kind,
                float(ref.abs().max()),
                float((ref - u).abs().max()),
                float((margin(ref, c) - margin(u, c)).abs().max()),
                float((u - u.round()).abs().mean()),
            )
    compare(y, native(), "native")
    shift = (ids.shape[1] - mask.sum(1))[:, None]
    ix = (idx(ids.size(1)) - shift) % ids.size(1)
    compare(m(ids.gather(1, ix), mask.gather(1, ix))[0], y, "left")
    for route in ("head", "unit"):
        site = (route, m.L // 2, 1)
        z = m(ids, mask, {site: 0.0})[0]
        compare(z, native(site), route)
        compare(
            m(ids, mask, {site: 0.0}, cache=(site[1], cache[site[1]]))[0], z, "cache"
        )
        compare(m(ids, mask, {site: 1.0})[0], y, "identity")
        compare(m(ids, mask)[0], y, "restore")
        wrong = m(ids, mask, {(route, site[1] + 1, 1): 0.0})[0]
        require(bool((wrong != z).any()), "wrong-layer fixture uninformative")
        logits, o = m(ids, mask, grad=True)
        a = o[route][site[1]]
        g = torch.autograd.grad(margin(logits, c).sum(), a)[0]
        slope = (a[:, 1] * g[:, 1]).sum(-1).detach()
        plus, minus = [margin(m(ids, mask, {site: 1 + e})[0], c) for e in (0.01, -0.01)]
        numerical = (plus - minus) / 0.02
        finite(slope, numerical)
        require(
            torch.allclose(slope, numerical, atol=0.003, rtol=0.05)
            and bool(((slope.abs() < 0.003) | (slope * numerical > 0)).all()),
            "gradient sign/scale",
        )
    injected = y.clone()
    injected[idx(len(c)), c[:, 0]] += 0.25
    require(
        torch.allclose(margin(injected, c), margin(y, c) + 0.25, atol=1e-5, rtol=0)
        and torch.equal(margin(y, c), -margin(y, c.flip(1))),
        "answer orientation",
    )
    require(m.before == m.checksum(), "parameters changed")
    return errors
