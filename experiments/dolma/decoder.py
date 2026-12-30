import csv, json, math, hashlib, sys
from pathlib import Path
import torch
import torch.nn.functional as F
from safetensors.torch import load_file
import numpy as np
from prepare import digest
from releases import HERE, cache

torch.backends.cuda.matmul.allow_tf32 = False
torch.set_num_threads(4)
device = "cuda" if torch.cuda.is_available() else "cpu"
steps = {
    int(r["step"]): r
    for r in csv.DictReader((HERE / "checkpoints.csv").open())
    if r["seed"] == "default"
}
steps[29052] = next(csv.DictReader((HERE / "checkpoints.csv").open()))


def panel():
    assert (
        digest(cache / "panel.npy")
        == json.loads((HERE / "inputs.json").read_text())["panel"]
    )
    return torch.tensor(np.load(cache / "panel.npy"), device=device, dtype=torch.long)


def rms(x):
    return (x.square().mean(-1, keepdim=True) + 1e-6).rsqrt()


class Decoder:
    def __init__(self, step):
        self.r = steps[step]
        self.folder = cache / self.r["revision"]
        path = self.folder / "model.safetensors"
        assert digest(path) == self.r["weight_sha256"]
        self.w = {
            k.removeprefix("model.transformer."): v
            for k, v in load_file(str(path), device=device).items()
        }
        assert sum(w.numel() for w in self.w.values()) == 76394880 and all(
            w.dtype == torch.float32 for w in self.w.values()
        )

    def layer(self, i, name):
        return self.w[f"blocks.{i}.{name}.weight"]

    def logits(self, x):
        return F.linear(x * rms(x) * self.w["ln_f.weight"], self.w["ff_out.weight"])

    def __call__(self, ids, observer=None, bypass=None, start=0, hidden=None):
        b, t = ids.shape
        x = self.w["wte.weight"][ids] if hidden is None else hidden
        freq = torch.outer(
            torch.arange(t, device=device).float(),
            10000 ** (-torch.arange(16, device=device) / 16),
        ).repeat(1, 2)
        c, s = freq.cos(), freq.sin()

        def rotate(a):
            return c * a + s * torch.cat((-a[..., 16:], a[..., :16]), -1)

        mask = torch.ones(t, t, device=device, dtype=torch.bool).triu(1)
        for i in range(start, 16):
            old = x

            def w(name):
                return self.layer(i, name)

            q, k, v = [
                a.reshape(b, t, 12, 32).transpose(1, 2)
                for a in F.linear(x * rms(x) * w("attn_norm"), w("att_proj")).chunk(
                    3, -1
                )
            ]
            A = (
                ((rotate(q) @ rotate(k).transpose(-1, -2)) / math.sqrt(32))
                .masked_fill(mask, -torch.inf)
                .softmax(-1)
            )
            heads = (A @ v).transpose(1, 2).reshape(b, t, 384)
            h = x + F.linear(heads, w("attn_out"))
            up, gate = F.linear(h * rms(h) * w("ff_norm"), w("ff_proj")).chunk(2, -1)
            product = F.silu(gate) * up
            x = h + F.linear(product, w("ff_out"))
            if observer is not None:
                observer(i, old, x, product, A, q, k, h, heads)
            if bypass == i:
                x = old
        return x


@torch.inference_mode()
def qualify(m):
    import hf_olmo
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(m.folder, local_files_only=True)
    assert tok.encode("red car.", add_special_tokens=False) == [433, 1113, 15]
    ref, info = AutoModelForCausalLM.from_pretrained(
        m.folder,
        local_files_only=True,
        output_loading_info=True,
        torch_dtype=torch.float32,
    )
    assert not any(info.values()), info
    ref.to(device).eval()
    ids = panel()[:2, :64]
    actual = {}
    expected = {}
    hooks = []

    def observe(i, old, x, p, A, *rest):
        if i in (0, 7, 15):
            actual[f"x{i}"] = x
            actual[f"p{i}"] = p
        assert A.triu(1).count_nonzero() == 0

    for i in (0, 7, 15):
        block = ref.model.transformer.blocks[i]
        hooks.append(
            block.register_forward_hook(
                lambda b, args, out, i=i: expected.update({f"x{i}": out[0]})
            )
        )
        hooks.append(
            block.ff_out.register_forward_pre_hook(
                lambda b, args, i=i: expected.update({f"p{i}": args[0]})
            )
        )
    expected["logits"] = ref(ids, use_cache=False).logits
    for hook in hooks:
        hook.remove()
    actual["logits"] = m.logits(m(ids, observe))
    hook = ref.model.transformer.blocks[7].register_forward_hook(
        lambda b, args, out: (args[0], out[1])
    )
    expected["bypass"] = ref(ids, use_cache=False).logits
    hook.remove()
    actual["bypass"] = m.logits(m(ids, bypass=7))
    assert torch.equal(actual["logits"], m.logits(m(ids)))
    assert torch.equal(m(ids), m(ids, hidden=m.w["wte.weight"][ids].clone()))
    shifted = ids.clone()
    shifted[:, 32:] = 1
    assert torch.equal(m(ids)[:, :32], m(shifted)[:, :32])
    errors = {k: (v - expected[k]).abs().max().item() for k, v in actual.items()}
    for k, v in actual.items():
        torch.testing.assert_close(v, expected[k], atol=0.003, rtol=0.0003)
    delta = (actual["bypass"] - actual["logits"]).abs().max().item()
    assert delta > 0.003
    return dict(
        errors=errors,
        known_effect=delta,
        parameters=sum(p.numel() for p in ref.parameters() if p.requires_grad),
        buffers=sum(p.numel() for p in ref.buffers()),
        embedding=m.w["wte.weight"].numel(),
        output=m.w["ff_out.weight"].numel(),
        tied=ref.get_input_embeddings().weight is ref.get_output_embeddings().weight,
        tokenizer=type(tok).__name__,
        vocab=len(tok),
        device=device,
        revision=m.r["revision"],
    )


if __name__ == "__main__":
    for step in (29052, 29042):
        result = qualify(Decoder(step))
        print(result, flush=True)
        (HERE / f"local-{step}.json").write_text(json.dumps(result, indent=2))
