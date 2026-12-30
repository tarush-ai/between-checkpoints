"""Restricted printable ASCII ByteLevel BPE. No tokenizers, regex or text preprocessing on host."""

import torch

from manifest import read, require
from runtime import D, idx, ten


def concatenate(parts):
    # Compact right-padded rows, preserve byte order and return zero lengths for padding.
    a = torch.cat(parts, 1)
    order = torch.argsort((a < 0).int(), dim=1, stable=True)
    return a.gather(1, order)[:, : int((a >= 0).sum(1).max())]


def literals(words):
    n = max(map(len, words))
    require(all(s.isascii() and s.isprintable() for s in words), "ASCII literal")
    return ten(
        [list(s.encode()) + [-1] * (n - len(s)) for s in words], dtype=torch.long
    )


class BPE:
    def __init__(self, root, policy):
        self.profile = policy["ascii_profile"]
        self.fingerprint = policy["tokenizer"]
        require(
            self.profile
            in ("gpt2", "split-digits", "space-digit-single", "split-triples"),
            "unknown pretokenizer",
        )
        require(
            policy["ascii_review"]
            and policy["special_review"]
            and policy["bos"] == "none",
            "unreviewed token semantics",
        )
        if (root / "tokenizer.json").exists():
            spec = read(root / "tokenizer.json")
            m = spec["model"]
            require(
                m["type"] == "BPE"
                and not any(
                    m.get(k)
                    for k in (
                        "dropout",
                        "continuing_subword_prefix",
                        "end_of_word_suffix",
                        "ignore_merges",
                    )
                ),
                "nonstandard BPE",
            )
            require(
                not spec.get("normalizer") or policy["ascii_normalization_identity"],
                "normalizer",
            )
            vocab = m["vocab"]
            merges = m["merges"]
        else:
            vocab = read(root / "vocab.json")
            merges = (root / "merges.txt").read_text().splitlines()
            if merges[0].startswith("#"):
                merges = merges[1:]
        base = [vocab[chr(i) if i != 32 else "Ġ"] for i in range(32, 127)]
        self.base = ten(base)
        self.size = max(vocab.values()) + 2
        pairs = [z.split(" ") if isinstance(z, str) else z for z in merges if z]
        data = ten([[vocab[a], vocab[b], vocab[a + b]] for a, b in pairs])
        codes = data[:, 0] * self.size + data[:, 1]
        self.codes, self.rank = codes.sort()
        self.ids = data[:, 2]
        self.inf = len(pairs)
        # Device-side inverse byte map, including byte lengths for span reconstruction.
        rows = []
        ids = []
        for token, num in vocab.items():
            if len(token) <= 128 and all(33 <= ord(c) < 127 or c == "Ġ" for c in token):
                ids.append(num)
                rows.append(
                    [32 if c == "Ġ" else ord(c) for c in token]
                    + [-1] * (128 - len(token))
                )
        self.inverse = torch.full((self.size, 128), -1, device=D, dtype=torch.int16)
        self.inverse[ten(ids)] = ten(rows, dtype=torch.int16)
        self.lengths = (self.inverse >= 0).sum(1)
        for text, gold in policy["native_vectors"].items():
            got, _ = self.encode(literals([text]))
            require(
                torch.equal(got[0, got[0] >= 0], ten(gold)),
                "native tokenizer fixture " + text,
            )
        require(
            {"red car.", " 7", " 42", 'He said "yes".', " leads", " is", " are"}
            <= set(policy["native_vectors"]),
            "insufficient reference vectors",
        )

    def boundaries(self, x):
        active = x >= 0
        sp = x == 32
        num = (x >= 48) & (x <= 57)
        alpha = ((x >= 65) & (x <= 90)) | ((x >= 97) & (x <= 122))
        cls = alpha.long() + 2 * num.long() + 3 * sp.long()
        prev = cls.roll(1, 1)
        start = (cls != prev) | sp
        attach = (
            ~num
            if self.profile in ("split-digits", "split-triples")
            else torch.ones_like(num)
        )
        start &= ~((prev == 3) & ~sp & attach)
        if self.profile in ("space-digit-single", "split-digits"):
            start |= num & (prev == 2)
        if self.profile == "split-triples":
            start |= num  # grammar and fixtures have at most two adjacent digits
            start &= ~(num & (prev == 2))
            require(
                not bool(
                    (num & num.roll(1, 1) & num.roll(2, 1) & num.roll(3, 1)).any()
                ),
                "long digit run",
            )
        start[:, 0] = True
        return start.cumsum(1) * active

    def encode(self, x):
        require(x.is_cuda and x.ndim == 2, "GPU bytes")
        groups = self.boundaries(x)
        tokens = torch.where(x >= 0, self.base[(x - 32).clamp_min(0)], -1)
        n, t = x.shape
        for _ in range(t):
            a, b = tokens[:, :-1], tokens[:, 1:]
            key = a * self.size + b
            q = torch.searchsorted(self.codes, key).clamp_max(len(self.codes) - 1)
            valid = (
                (self.codes[q] == key) & (groups[:, :-1] == groups[:, 1:]) & (b >= 0)
            )
            ranks = torch.where(valid, self.rank[q], self.inf)
            # Merge the leftmost best pair in each independent pretoken.
            value = ranks * (t + 1) + idx(t - 1)
            best = torch.full(
                (n, t + 1), (self.inf + 1) * (t + 1), device=D, dtype=torch.long
            )
            best.scatter_reduce_(1, groups[:, :-1], value, reduce="amin")
            pick = (best.gather(1, groups[:, :-1]) == value) & valid
            if not bool(pick.any()):
                break
            merged = torch.where(pick, self.ids[self.rank[q]], a)
            tokens = torch.cat([merged, tokens[:, -1:]], 1)
            dead = torch.nn.functional.pad(pick, (1, 0))
            order = torch.argsort(dead.int(), dim=1, stable=True)
            tokens = tokens.masked_fill(dead, -1).gather(1, order)
            groups = groups.masked_fill(dead, 0).gather(1, order)
        lengths = torch.where(tokens >= 0, self.lengths[tokens], 0)
        ends = lengths.cumsum(1)
        pos = idx(t).expand(n, t).contiguous()
        token = torch.searchsorted(ends, pos, right=True).clamp_max(t - 1)
        off = pos - (ends - lengths).gather(1, token)
        decoded = self.inverse[tokens.gather(1, token), off.clamp(0, 127)]
        require(
            bool(
                (
                    ((decoded == x) | (x < 0)).all(1) & (ends[:, -1] == (x >= 0).sum(1))
                ).all()
            ),
            "byte round trip",
        )
        return tokens, ends

    def eligible(self, prefix, answers, cue):
        n = len(prefix)
        # Both continuations are tokenized in full context. No isolated suffix assumption.
        seq, ends = self.encode(prefix)
        size = (seq >= 0).sum(1)
        ok = (size > 0) & (size <= 128)
        labels = []
        for a in answers:
            joined = concatenate([prefix, a])
            full, _ = self.encode(joined)
            same = (
                ((seq == full[:, : seq.shape[1]]) | (seq < 0)).all(1)
                if full.size(1) >= seq.size(1)
                else (
                    (seq[:, : full.size(1)] == full) | (seq[:, : full.size(1)] < 0)
                ).all(1)
            )
            ok &= same & ((full >= 0).sum(1) == size + 1)
            labels.append(full[idx(n), size.clamp_max(full.size(1) - 1)])
        ok &= labels[0] != labels[1]

        def pad(z, v):
            return torch.nn.functional.pad(
                z[:, :128], (0, max(0, 128 - z.size(1))), value=v
            )

        # Spans are half-open and include the leading space where present.
        begin = (ends <= cue[:, 0:1]).sum(1).minimum(size)
        finish = ((ends < cue[:, 1:2]).sum(1) + 1).minimum(size)
        ok &= begin < finish
        return ok, dict(
            ids=pad(seq, -1).clamp_min(0),
            mask=pad(seq, -1) >= 0,
            choice=torch.stack(labels, 1),
            length=size,
            byte_end=pad(ends, 0),
            span=torch.stack([begin, finish], 1),
        )
