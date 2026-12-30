"""Disposable constructions. The reader is specified by the assay, never the writer."""

import torch
from torch.nn.functional import linear

from banks import LEX, cat, choose, select
from manifest import require
from runtime import D, gen, idx
from search import Problem
from tokenizer_gpu import literals
from verify_forward import margin

READER = (14, 2)
# Regular singulars. Group all eight frames of the same noun in one resampling unit.
NOUNS = """acorn anchor angel ant arch arena arrow athlete aunt badge balcony balloon banana barrel basket bat bath battery beach bear beard beast bee bell bench bicycle bird blade blanket boat bone book boot bottle bowl boy branch bridge brother brush bucket building bus butterfly cabin cake camera candle captain car card carpet castle cat cave chair champion chef chicken childless church circle clock coat coin college computer cook corner cow cup curtain customer dancer desk diamond dog doll door dragon driver duck eagle ear editor egg elephant engine eye factory farmer father field film fishery flower forest friend frog fruit garden girl glass goat guest guitar hammer hand hat head hill horse hospital hotel house island jacket judge key king kitchen knife lake lamp lion machine map market meal mirror model monkey mountain mouse museum nurse ocean office orange owner page painter palace park passenger pen pencil phone photo piano picture pilot plane planet plate player pocket queen rabbit radio restaurant ring river road rock roof room school teacher student scientist seat ship shirt shoe shop singer sister snake soldier spoon star station stone store street table tiger tool town toy train tree truck uncle visitor wall watch window woman worker writer zoo accountant assistant banker builder clerk consultant detective director doctor engineer guard hunter inspector lawyer manager mechanic musician officer partner photographer politician priest producer reporter researcher secretary senator servant speaker surgeon technician tourist volunteer waiter winner witness actor adult animal apartment artist author baby bag ball bank bed belt board boss button cafe camp client coach cousin daughter device fan flight game group idea job leader letter light member message movie name parent patient plant product professor reader report robot scientist sign song team ticket tourist user village year sailor conductor dancer printer dragonfly panther fox antelope rabbit parrot dolphin penguin elephant eagle gardener farmer collector scientist pianist drummer surgeon diplomat director swimmer singer climber sailor soldier dentist scholar official graduate cousin resident passenger farmer developer poet student ranger scholar cobbler minister shepherd florist librarian photographer carpenter sailor plumber merchant tailor mechanic sailor composer courier""".split()
# Avoid nonregular forms and duplicate clusters. The verification key never depends on nouns.
EXCLUDE = set(
    "balcony battery beach branch brush bus butterfly childless church fishery glass knife mouse secretary watch woman baby boss coach dragonfly fox".split()
)


def agreement(codec, master, verify=False, transfer=False):
    pool = list(
        dict.fromkeys(
            w
            for w in NOUNS
            if w not in EXCLUDE
            and w not in {v for bank in LEX for v in bank[1].split()}
        )
    )
    require(len(pool) >= 192, "noun reserve")
    perm = torch.randperm(len(pool), device=D, generator=gen(master, "nouns"))
    names = perm[64:192] if verify else perm[:64]
    j = idx(len(names) * 8)
    noun = select(pool, names[j // 8])
    subject = cat(noun, choose(j % 2 == 1, "s", ""))
    attract = choose(j % 4 >= 2, "s", "")
    prep = choose(j % 8 >= 4, " behind the ", " beside the ")
    # Switch attractor lexemes with bank. Never use a subject as the attractor.
    item = "fountain" if verify else "fence"
    x = cat(
        "The ",
        subject,
        " (" if transfer else "",
        prep if not transfer else choose(j % 8 >= 4, "behind the ", "beside the "),
        item,
        attract,
        ")" if transfer else "",
    )
    ids, _ = codec.encode(x)
    labels, _ = codec.encode(literals([" is", " are"]))
    require(bool(((labels >= 0).sum(1) == 1).all()), "agreement suffix")
    return ids.clamp_min(0), ids >= 0, labels[(j[:, None] + idx(2)) % 2, 0]


def copying(master, verify=False):
    n = 128 if verify else 64
    g = gen(master, "lists", verify)
    a = torch.stack(
        [torch.randperm(50252, device=D, generator=g)[:38] + 2 for _ in range(n)]
    )
    eos = torch.full((n, 1), 50279, device=D)
    x = torch.cat((eos, a[:, :24], a[:, :12]), 1)
    broken = x.clone()
    broken[:, -12:] = a[:, 24:36]
    data = torch.stack((x, broken), 1).flatten(0, 1)
    return (
        data,
        torch.ones_like(data, dtype=torch.bool),
        a[:, [12, 36]].repeat_interleave(2, 0),
    )


def documents(codec, master, verify=False):
    # Binder supplies only the current bank of independently reviewed fresh
    # public prose, one excerpt per document. The verification bank is withheld.
    n = 128 if verify else 64
    require(len(codec.documents) == n, "natural document reserve")
    text = literals(codec.documents)
    ids, ends = codec.encode(text)
    require(bool(((ids >= 0).sum(1) >= 32).all()), "document lengths")
    g = gen(master, "word-order", verify)
    word = (text == 32).cumsum(1)
    frontier = word[idx(n), ends[:, 31] - 1]
    require(bool((frontier > 3).all()), "interior word support")
    for attempt in range(12):
        ranks = torch.rand((n, text.size(1) + 1), device=D, generator=g)
        ranks[:, 0] = -1
        # The word containing token 32 and the unused suffix keep their positions.
        order = (
            ranks.gather(1, word)
            .masked_fill(word >= frontier[:, None], 2)
            .argsort(dim=1, stable=True)
        )
        rnd, _ = codec.encode(text.gather(1, order))
        valid = ((rnd >= 0).sum(1) == (ids >= 0).sum(1)) & (
            rnd[:, :32] != ids[:, :32]
        ).any(1)
        if attempt == 0:
            permuted = rnd
            ok = valid
        else:
            permuted = torch.where((valid & ~ok)[:, None], rnd, permuted)
            ok |= valid
        if bool(ok.all()):
            break
    require(bool(ok.all()), "permutation length")
    x = torch.stack((ids[:, :32], permuted[:, :32]), 1).flatten(0, 1)
    require(
        len(ids[:, :32].unique(dim=0)) == n and bool((x >= 0).all()), "unique documents"
    )
    return x, torch.ones_like(x, dtype=torch.bool), idx(n * 2)


class Copy(Problem):
    routes = ("head",)
    mode = "copy"

    def run(self, b, sites=(), capture=False, grad=False, identity=False):
        x, mask, c = b
        y, o = self.m(
            x, mask, {s: float(identity) for s in sites}, capture=capture, grad=grad
        )
        return y.log_softmax(1)[idx(len(y)), c[:, 0]], o


class Agree(Problem):
    routes = ("head",)
    mode = "donor"
    need = 2

    def run(self, b, sites=(), capture=False, grad=False, identity=False):
        x, mask, c = b
        edits = {}
        if sites:
            _, full = self.m(x, mask, capture=True)
            edits = {
                s: (1.0 if identity else full["head"][s[1]][idx(len(x)) ^ 1, s[2]])
                for s in sites
            }
        y, o = self.m(x, mask, edits, capture=capture, grad=grad)
        return margin(y, c), o


def reader_response(m, obs, z):
    # z[B, alternatives, W]. Query is recomputed after RMS and rotary. No K/V change.
    i, h = READER
    _, keys, values, pos, mask, _, _ = obs
    b = m.blocks[i]
    s = slice(h * m.d, (h + 1) * m.d)
    q = linear(m.norm(z, b["a"]), b["qkv"][s])
    q = m.rope(q[:, None], pos[:, None])[:, 0]
    att = (
        ((q @ keys.transpose(1, 2)) / m.d**0.5)
        .masked_fill(~mask[:, None], -torch.inf)
        .softmax(-1)
    )
    return att[:, :, 0], linear(att @ values, b["o"][:, s]).norm(dim=-1)


class Query(Problem):
    mode = "query"
    routes = ("unit",)
    single = True

    def site(self, r, j):
        return (r, READER[0] - 1, int(j))

    def run(self, b, sites=(), capture=False, grad=False, identity=False):
        x, mask, _ = b
        _, o = self.m(x, mask, capture=True, reader=READER)
        i = READER[0] - 1
        a = o["unit"][i].detach().requires_grad_(grad)
        obs = o["reader"]
        z = obs[0]
        W = self.m.blocks[i]["down"]
        # Zero-valued differentiable residual delta freezes all paths except query.
        if grad:
            z = z + linear((a - a.detach()).squeeze(-1), W)
        for _, _, u in sites:
            z = z - a[:, u] * W[:, u] * float(not identity)
        mass, n = reader_response(self.m, obs, z[:, None])
        if not sites:
            require(
                torch.allclose(mass[:, 0], obs[5], atol=2e-5, rtol=1e-4), "query parity"
            )
        return mass[:, 0], {"unit": [a], "reader": obs, "projected": n[:, 0]}


def make(m, t, codec, master, verify=False, transfer=False):
    if t == "M019":
        return Copy(m, t, copying(master, verify), master)
    if t == "M020":
        return Query(m, t, documents(codec, master, verify), master)
    return Agree(m, t, agreement(codec, master, verify, transfer), master)
