"""Candidate revisions, search definitions, stable labels and seeds."""

import csv
import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE
PACKAGE = "c3c5e253910456465d14641a69869ba530c8113097b9bf5f1dd05402ccf26d14"
TASKS = ("M019", "M026", "M023", "M031", "M027", "M032", "M033")
METHODS = ("random", "activation", "attribution")
KS = (4, 8, 16)
ROUTES = ("head", "unit")
ASSAYS = ("M019", "M020", "M026")
ARMS = (
    "clean",
    "identity",
    "head",
    "head_a",
    "head_b",
    "head_restore",
    "unit",
    "unit_a",
    "unit_b",
    "unit_restore",
)
FAMILY = 15806
REF = "dolma60"


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(p):
    with Path(p).open("rb") as f:
        h = hashlib.sha256()
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
        return h.hexdigest()


def pack(x):
    return json.dumps(
        x, sort_keys=True, ensure_ascii=True, separators=(",", ":"), allow_nan=False
    ).encode()


def digest(x):
    return hashlib.sha256(pack(x)).hexdigest()


def read(p):
    def unique(pairs):
        d = dict(pairs)
        require(len(d) == len(pairs), "duplicate JSON field")
        return d

    return json.loads(
        Path(p).read_bytes(),
        object_pairs_hook=unique,
        parse_constant=lambda x: require(False, x),
    )


def csvrows(name):
    with (ROOT / name).open() as f:
        return list(csv.DictReader(f))


def roster(cal=False):
    return {
        r["model"]: r
        for r in csvrows("candidates.csv")
        if not cal or r["calibration"] == "1"
    }


def source():
    return digest(
        {p.name: sha(p) for p in sorted(HERE.glob("*.py"))}
        | {"requirements": sha(HERE / "requirements.txt"), "package": PACKAGE}
    )


def put(p, x):
    p = Path(p)
    p.parent.mkdir(exist_ok=True, parents=True)
    temp = p.with_name(p.name + ".partial")
    with temp.open("xb") as f:
        f.write(pack(x))
        f.flush()
        os.fsync(f.fileno())
    os.link(temp, p)
    temp.unlink()
    require(pack(read(p)) == pack(x), f"readback {p}")
    return sha(p)


def keyed(rows, fields, expected):
    keys = [tuple(str(r[f]) for f in fields) for r in rows]
    require(
        len(set(keys)) == len(keys) and keys == list(expected),
        "duplicate, missing, reordered or foreign rows",
    )


def keys(models, tasks=TASKS, ks=KS):
    for m in models:
        for t in tasks:
            for a in METHODS:
                for k in ks:
                    yield m, t, a, k


def tag(*key):
    return ".".join(map(str, key))


def seed(*key):
    return int(digest(list(key))[:15], 16)
