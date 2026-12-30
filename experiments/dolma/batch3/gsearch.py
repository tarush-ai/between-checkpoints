from grammar import *

m = Decoder(29052)
words = [(s, s + "s") for s in regular[:128]]
for fmts in [
    ["The {}", "This morning the {}", "Right now the {}"],
    ["The {} in the room", "The {} in the hall", "The {} in the building"],
    [
        "One of the people saw that the {}",
        "We heard that the {}",
        "They said that the {}",
    ],
]:
    zs = []
    for fmt in fmts:
        P = panelg(words, fmt)
        gap, a, b, s = collect(m, P, trace=True)
        zs.append(torch.stack([nsi(v) for v in [a, a[::2], a[1::2]]]))
    z = torch.stack(zs).min(0).values
    for u in z:
        print(
            fmts[0],
            u.max(),
            [(i, round(float(v), 2)) for i, v in enumerate(u.max(1).values) if v > 2],
            flush=True,
        )
    write("gs" + str(len(fmts[0])), z.tolist())
