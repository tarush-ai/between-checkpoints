from analyze import *
from difflib import SequenceMatcher


def pairs(s):
    x = s.split()
    return list(zip(x[::2], x[1::2]))


lex = pairs(
    """mouse ratón bear oso duck pato pig cerdo cow vaca sheep oveja goat cabra chicken pollo
orange naranja peach melocotón strawberry fresa grape uva meat carne rice arroz potato patata carrot zanahoria
finger dedo ear oreja arm brazo leg pierna neck cuello nose nariz blood sangre bone hueso
money dinero city ciudad village pueblo song canción game juego gardenyard patio dress vestido hat sombrero""".replace(
        "gardenyard", "courtyard"
    )
)
phrases = [
    ("I would like to drink", "Me gustaría beber", "water", "agua"),
    ("The capital of", "La capital de", "Spain", "España"),
    ("Thank you very", "Muchas", "much", "gracias"),
    ("My father and my", "Mi padre y mi", "mother", "madre"),
    ("Once upon a", "Había una", "time", "vez"),
    ("Today is the first day of the", "Hoy es el primer día del", "year", "año"),
    ("She closed her", "Ella cerró los", "eyes", "ojos"),
    ("The color of the", "El color del", "sky", "cielo"),
    ("Good morning and good", "Buenos días y buenas", "night", "noches"),
    ("He opened the", "Él abrió la", "door", "puerta"),
    ("I love", "Te", "you", "quiero"),
    ("Ladies and", "Damas y", "gentlemen", "caballeros"),
]
exceptions = pairs("""make made say said pay paid find found hear heard hold held stand stood understand understood meet met win won
sit sat get got forget forgot hide hid bite bit feed fed lead led deal dealt read read shoot shot""")
nonce = "dax narp glorp blick vash zorp fleep crall nush fint zark drish plimble snarf wugle dreep gorp jalk trest fleckle".split()
templates = [
    "Bilingual vocabulary list\nEnglish word: {}\nSpanish equivalent:",
    "Bilingual vocabulary list\nSpanish word: {}\nEnglish equivalent:",
    "We sometimes {}. {} we ___. A: {}. B: {}. Answer:",
]


def prompts():
    rows = []
    for j, p in enumerate(lex):
        for d in range(2):
            rows.append(
                [0, j, d, 0, templates[d].format(p[d]), [p[1 - d], lex[j ^ 1][1 - d]]]
            )
    for i, (a, b, c, d) in enumerate(phrases):
        rows.extend([[0, i, 0, 0, a, [c, d]], [0, i, 1, 0, b, [d, c]]])
    tests = []
    for group in range(3):
        for j, (stem, y) in enumerate(exceptions):
            w = nonce[j] if group < 2 else stem
            reg = w + (
                "d"
                if w.endswith("e")
                else "ted"
                if w in ["sit", "get", "forget"]
                else "ned"
                if w == "win"
                else "ed"
            )
            answers = [reg, w] if group < 2 else [y, reg]
            for order in range(2):
                tests.append(
                    templates[2].format(
                        w,
                        "Usually" if group == 1 else "Yesterday",
                        *answers[:: 1 - 2 * order],
                    )
                )
    return rows, tests


def patch(m, tests):
    ids, j = pad(list(map(enc, tests)))
    cache6 = {}

    def tap(i, o, x, p, A, q, k, h, heads):
        if i in [7, 12]:
            cache6[i] = (x, end(x - h, j))

    labels = T([enc(" A")[0], enc(" B")[0]])

    def margin(x):
        z = m.logits(end(x, j))[:, labels]
        return arr(z[:, 0] - z[:, 1]).reshape(3, 20, 2) * [1, -1]

    vals = [margin(m(ids, tap))]
    for i, (x, u) in cache6.items():
        for donor in [u.view(3, 20, 2, -1).flip(2), u.view(3, 20, 2, -1).roll(1, 1)]:
            h = x.clone()
            h[torch.arange(len(j)), j] += donor.reshape_as(u) - u
            vals.append(margin(m(ids, start=i + 1, hidden=h)))
    return np.array(vals)


def run():
    rows, tests = prompts()
    save("repair_prompts", [lex, phrases, exceptions, nonce, rows, tests])
    for s in S:
        m = Decoder(s)
        # reuse full-string scorer without the translation-generation pass
        lp = score(m, [[62, *x[1:]] for x in rows])["lpNone"]
        np.savez(f"repair{s}.npz", lp=lp, patch=patch(m, tests))
        print(s, flush=True)


def stats():
    allrows = []
    mask = (
        np.array([SequenceMatcher(None, *p).ratio() < 0.5 for p in lex])
        .reshape(-1, 2)
        .all(1)
    )
    for s in S:
        z = np.load(f"repair{s}.npz")
        v = z["lp"][:, 0] - z["lp"][:, 1]
        tr = v[:64].reshape(16, 2, 2).mean(1)
        p = z["patch"].mean(-1)
        allrows.append(
            dict(
                step=s,
                translation=ci(tr, 8),
                low_similarity=ci(tr[mask], 8),
                n=int(mask.sum()),
                phrase=ci(np.delete(v[64:].reshape(-1, 2), [1, 2], 0).mean(1), 8),
                nonce=ci(p[0, 0] - p[0, 1], 8),
                exception=ci(p[0, 2], 8),
                patch=ci((p[[2, 4], 2] - p[[1, 3], 2]).T, 8),
            )
        )
    save("repair_results", allrows)


if __name__ == "__main__":
    if len(sys.argv) == 1:
        run()
    stats()
