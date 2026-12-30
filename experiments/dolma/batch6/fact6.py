from analyze import *

cities = "Tuscaloosa|Wasilla|Tempe|Pine Bluff|San Jose|Boulder County|Waterbury|Milford|Fort Lauderdale|Savannah|Hilo|Coeur d’Alene|Champaign|Gary|Cedar Falls|Lawrence|Paducah|Metairie|Biddeford|Rockville|Springfield|Kalamazoo|Mankato|Tupelo|Springfield|Great Falls|Bellevue|Sparks|Akron|Edmond|Corvallis|Erie|Murfreesboro|El Paso|Logan|Barre|Norfolk|Yakima|Appleton|Gillette".split(
    "|"
)
for i, c in [
    (5, "Pueblo"),
    (9, "Athens"),
    (10, "Kapolei"),
    (24, "Independence"),
    (36, "Lynchburg"),
]:
    cities[i] = c
templates = [
    "The American city of {} lies in the {} of",
    "A guidebook lists {} as part of the {} of",
]


def panel4():
    return [
        f.format(c, t) for c in cities for f in templates for t in ["state", "country"]
    ]


def run4():
    assert len(cities) == len(items["facts"])
    prompts = panel4()
    save("fourth_prompts", prompts)
    for s in S:
        m = Decoder(s)
        a = list(map(enc, prompts))
        out = []
        for _ in range(4):
            ids, j = pad(a)
            z = arr(m.logits(end(m(ids), j)).argmax(-1)).tolist()
            out.append(z)
            for p, v in zip(a, z):
                p.append(v)
        np.save(f"fourth{s}.npy", np.array(out).T)
        print(s, flush=True)


def analyze4():
    rows = []
    for s in S:
        words = [
            tok.decode(p.tolist(), skip_special_tokens=False).lstrip()
            for p in np.load(f"fourth{s}.npy")
        ]
        y = np.array(
            [
                next(
                    (q for q in items["states"] if re.match(re.escape(q) + r"\b", w)),
                    "",
                )
                for w in words
            ]
        ).reshape(40, 2, 2)
        valid = y != ""
        exact = y[:, :, 0] == np.array([p[0] for p in items["facts"]])[:, None]
        wrong = valid[:, :, 0] & ~exact
        rows.append(
            dict(
                step=s,
                valid=valid.mean((0, 1)),
                excess=ci(valid[:, :, 0].mean(1) - valid[:, :, 1].mean(1), 26),
                exact=ci(exact.mean(1)),
                both=exact.all(1).mean(),
                wrong=ci(wrong.mean(1)),
                wrong_given_type=wrong.sum() / max(valid[:, :, 0].sum(), 1),
            )
        )
    save("fourth", rows)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        run4()
    analyze4()
