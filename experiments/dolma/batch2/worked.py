from base import *
import re


def generate(m, prompts, limit):
    # left-pad and mask padding, preserving relative positions under RoPE
    ids = [enc(s) for s in prompts]
    n = len(ids)
    T = max(map(len, ids))
    token = torch.tensor([[0] * (T - len(a)) + a for a in ids])
    pad = T - torch.tensor(list(map(len, ids)))
    t = T + limit
    angles = torch.outer(
        torch.arange(t).float(), 10000 ** (-torch.arange(16) / 16)
    ).repeat(1, 2)
    mem = []
    outputs = [[] for _ in ids]
    done = [None] * n
    for step in range(limit):
        x = m.w["wte.weight"][token]
        a = T + step
        b = a - token.shape[1]
        mask = (torch.arange(a)[None, None, None, :] >= pad[:, None, None, None]) & (
            torch.arange(a)[None, :] <= torch.arange(b, a)[:, None]
        )

        def rot(z):
            return angles[b:a].cos() * z + angles[b:a].sin() * torch.cat(
                [-z[..., 16:], z[..., :16]], 3
            )

        for i in range(16):
            q, k, v = [
                h.view(n, -1, 12, 32).transpose(1, 2)
                for h in F.linear(
                    x * rms(x) * m.layer(i, "attn_norm"), m.layer(i, "att_proj")
                ).chunk(3, -1)
            ]
            if not step:
                mem.append(torch.empty(2, n, 12, t, 32))
            K, V = mem[i]
            K[:, :, b:a] = rot(k)
            V[:, :, b:a] = v
            heads = F.scaled_dot_product_attention(
                rot(q), K[:, :, :a], V[:, :, :a], attn_mask=mask
            )
            x = mlp(
                m,
                i,
                x
                + F.linear(heads.transpose(1, 2).reshape_as(x), m.layer(i, "attn_out")),
            )
        logits = m.logits(x[:, -1])
        token = logits.argmax(1, True)
        if step < 2:
            j = 0
            ref = m.logits(m(torch.tensor([ids[j] + outputs[j]]))[:, -1])
            torch.testing.assert_close(logits[:1], ref, atol=0.003, rtol=0.0003)
        for j, k in enumerate(token.flatten().tolist()):
            if done[j]:
                continue
            s = outputs[j]
            s.append(k)
            if k == 50279:
                done[j] = "eos"
            elif any(
                s[-r:] == s[-2 * r : -r] == s[-3 * r : -2 * r] == s[-4 * r : -3 * r]
                for r in range(4, min(128, len(s) // 4) + 1)
            ):
                done[j] = "loop"
            elif "\nQuestion:" in tok.decode(s) or "\nQ:" in tok.decode(s):
                done[j] = "next"
        if all(done):
            break
    return [
        dict(text=tok.decode(y), length=len(y), stop=d or "limit")
        for d, y in zip(done, outputs)
    ]


questions = [json.loads(r) for r in open("inputs/gsm.jsonl")][32:96]
examples = [json.loads(r) for r in open("inputs/gsm_train.jsonl")][:3]
prefix = "".join(
    "Question: " + r["question"] + "\nAnswer: " + r["answer"] + "\n\n" for r in examples
)
for step in [29052, 29042]:
    m = Decoder(step)
    prompts = [prefix + "Question: " + r["question"] + "\nAnswer:" for r in questions]
    result = []
    for i in range(0, len(prompts), 8):
        result += generate(m, prompts[i : i + 8], 1152)
        for r, ex in zip(result, questions):
            r["gold"] = ex["answer"].split("#### ")[1]
            r["raw_marker_match"] = r["gold"] in re.findall(
                r"####\s*([\d,.\-]+)", r["text"]
            )
        write(f"worked{step}", result)
        print(
            step,
            i,
            max(z["length"] for z in result),
            sum(z["raw_marker_match"] for z in result),
            flush=True,
        )
