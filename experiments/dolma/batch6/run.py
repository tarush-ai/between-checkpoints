from geometry import *
from releases import repo
import subprocess


def fetch(step):
    r = steps[step]
    dest = cache / r["revision"]
    dest.mkdir(exist_ok=True)
    p = dest / "model.safetensors"
    if not p.exists():
        raise FileNotFoundError(p)
    assert digest(p) == r["weight_sha256"]


def sample(m):
    torch.manual_seed(606)
    a = concept(m, 0, True)
    a.update(score(m, language()[:8] + language()[308:316], True))
    # compare deterministic edits only
    return {k: (v[:2] if k.startswith("e") else v) for k, v in a.items()}


def bench():
    m = Decoder(29052)
    sample(m)
    t = time.monotonic()
    a = sample(m)
    dt = time.monotonic() - t
    if device == "cpu":
        np.savez("cpu.npz", seconds=dt, **a)
        print(dt)
        return
    c = np.load("cpu.npz")
    err = {}
    for k, v in a.items():
        err[k] = float(np.max(abs(v - c[k])))
        np.testing.assert_allclose(v, c[k], atol=0.003, rtol=0.0003)
        if k.startswith("e"):
            for b in [v[0, :, 0] - v[0, :, 1], np.diff(v[1] - v[0], axis=-1).ravel()]:
                pass
            for fn in [
                lambda x: np.diff(x[0], axis=-1),
                lambda x: np.diff(x[1] - x[0], axis=-1),
            ]:
                ref = fn(c[k])
                assert np.all(
                    np.sign(ref[abs(ref) > 0.003]) == np.sign(fn(v)[abs(ref) > 0.003])
                )
    assert dt < float(c["seconds"])
    json.dump(
        dict(
            cpu=float(c["seconds"]),
            cuda=dt,
            errors=err,
            torch=torch.__version__,
            gpu=torch.cuda.get_device_name(),
            tf32=torch.backends.cuda.matmul.allow_tf32,
        ),
        open("parity.json", "w"),
        indent=1,
    )


def full(st):
    if device == "cuda":
        fetch(st)
    m = Decoder(st)
    torch.manual_seed(606)
    t = time.monotonic()
    out = geometry(m)
    print("geometry", time.monotonic() - t, flush=True)
    for r in range(2):
        out.update(concept(m, r))
    print("grad", time.monotonic() - t, flush=True)
    out.update(score(m, language()))
    assert all(np.isfinite(v).all() for v in out.values())
    np.savez(f"s{st}.npz", **out)
    print(st, time.monotonic() - t, flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "bench":
        bench()
    else:
        for s in sys.argv[1:]:
            full(int(s))
