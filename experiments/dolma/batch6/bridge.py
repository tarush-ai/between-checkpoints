"""Check CPU against exported CUDA geometry using the same probe hosts."""

from geometry import *

m = Decoder(29052)
a = geometry(m, True)
z = np.load("s29052.npz")
errors = {}
counts = []
for k, v in a.items():
    w = z[k]
    if k.startswith("pc"):
        v = v * np.sign((w * v).sum(-1, keepdims=True))
    if k.startswith("pr"):
        w = w[:1]
    if k.endswith("_64") and k.startswith("path"):
        w = w[..., :32]
    if k.startswith("tv"):
        w = w[0, :96]
        v = v[0]
    if k.startswith("map"):
        for sign in [1, -1]:
            counts.append(int(((v[1] * sign >= 2) != (w[1] * sign >= 2)).sum()))
    errors[k] = float(abs(w - v).max())
print(
    {
        prefix: max(a for k, a in errors.items() if k.startswith(prefix))
        for prefix in ["pc", "pr", "map", "tv", "path"]
    },
    sum(counts),
)
json.dump(
    dict(errors=errors, threshold_flips=sum(counts)), open("bridge.json", "w"), indent=1
)
