"""Use the local accelerator only after comparing per-document losses with CPU."""

from dev import *
import decoder


def measure(m, name):
    isreserve = name == "reserve"
    out = []
    ix = torch.arange(33, 62) if isreserve else torch.arange(41, 57)

    def loss(x, t):
        return F.cross_entropy(
            m.logits(x).flatten(0, 1), t.flatten(), reduction="none"
        ).view(len(x), -1)

    for b in torch.tensor(
        np.load(D / (name + ".npy"))[: 192 if isreserve else 128], dtype=torch.long
    ).split(8):
        y = m(b.to("mps"))
        e = loss(y[:, ix - 1], b[:, ix].to("mps"))
        l = loss(y[:, ix + 449], b[:, ix + 450].to("mps"))
        if isreserve:
            short = m(b[:, 450:].to("mps"))
            s = loss(short[:, ix - 1], b[:, ix + 450].to("mps"))
            out.append(
                torch.stack(
                    [(e - l).mean(1), (s - l).mean(1), e[:, 16] - l[:, 16]], 1
                ).cpu()
            )
        else:
            out.append((e - l).cpu())
    return torch.cat(out).numpy()


def load_metal(i):
    decoder.device = "cpu"
    m = Decoder(i)
    m.w = {k: v.to("mps") for k, v in m.w.items()}
    decoder.device = "mps"
    return m


if __name__ == "__main__":
    errors = {}
    for i in [0, 1250, 2500]:
        m = load_metal(i)
        for name, ref in [
            ("fresh", np.load(D / f"state{i}.npz")["loss"]),
            ("reserve", np.load(D / f"loss{i}.npy")),
        ]:
            print(time.ctime(), i, name, flush=True)
            x = measure(m, name)
            errors[str(i) + name] = float(np.max(abs(x - ref)))
            print(errors, flush=True)
            np.testing.assert_allclose(x, ref, atol=0.003, rtol=0.0003)
    write("metal_check", errors)
    while True:
        missing = [i for i in grid if not (D / f"loss{i}.npy").exists()]
        if not missing:
            break
        ready = [
            i
            for i in missing
            if (cache / steps[i]["revision"] / "model.safetensors").exists()
        ]
        if not ready:
            time.sleep(15)
            continue
        i = ready[-1]
        m = load_metal(i)
        a = measure(m, "reserve")
        if not (D / f"loss{i}.npy").exists():
            np.save(D / f"loss{i}.npy", a)
        print(time.ctime(), i, ci(a), flush=True)
