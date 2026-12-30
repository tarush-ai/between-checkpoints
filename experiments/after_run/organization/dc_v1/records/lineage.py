"""Manifest metadata only. No path traversal, archive open or implicit fallback."""
import hashlib
import json
import re
from dataclasses import dataclass

END = 29052
BOUNDARY = 2880
ROOTS = ("history/steps", "history/spool")
PINS = {
    2880: "93dee9449905a44c972f6cd468f414e2be93b0d31b778e35e8f201f8cb095e4e",
    END: "c11287c6063bba98d072aff1d22e50cde0b8453143dc1b483278abb3211dbca8",
}


class Invalid(ValueError):
    """Only fixed diagnostic codes may cross the provider boundary."""


class Missing(LookupError):
    pass


def require(ok, code="invalid"):
    if not ok:
        raise Invalid(code)


def canonical(x):
    return json.dumps(x, sort_keys=True, ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def digest(x):
    return hashlib.sha256(canonical(x)).hexdigest()


def pin(value):
    require(isinstance(value, str) and re.fullmatch("[a-f0-9]{64}", value), "digest")
    return value


def tier(k):
    require(type(k) is int and 0 <= k <= END, "date")
    if k == 0:
        return "native"
    if k == END or k % 240 == 0:
        return "full"
    return "weights" if k % 20 == 0 else "observation"


@dataclass(frozen=True)
class Record:
    k: int
    manifest: str
    observation: str
    snapshot: str | None
    state: str | None
    restart: bool

    def origin(self):
        return dict(state=self.k, batch=self.k or None, pre=self.k-1 if self.k else None,
                    root=ROOTS[int(self.k > BOUNDARY)], head=self.manifest,
                    observation=self.observation, snapshot=self.snapshot, state_hash=self.state,
                    restart=self.restart)


def join(catalog, expected, lineage, mask):
    """Verify the full chain independently, including links behind withheld spans.
    Only accepted manifest headers (never data handles) are in this projection.
    """
    require(digest(catalog) == pin(expected), "catalog altered")
    require(catalog["v"] == 1 and catalog["readonly"] is True and
            catalog["lineage"] == lineage and lineage["model"] == "reference60" and
            lineage["seed"] == "6198" and lineage["branch"] == "intact" and
            catalog["mask"] == mask and catalog["chain_verified"] is True and
            catalog["pins"] == {str(k): h for k, h in PINS.items()}, "provenance")
    pin(catalog["verification_receipt"])
    out = {}
    for r in catalog["records"]:
        k = r["k"]
        kind = tier(k)
        require(k not in out and r["tier"] == kind and r["root"] == ROOTS[int(k > BOUNDARY)]
                and r["path"] == str(k) and r["published"] is True, "duplicate/root")
        h = pin(r["manifest"])
        require(h == PINS.get(k, h) and r["bytes"] == (51394784 if k else 29767904),
                "manifest/extent")
        if k <= BOUNDARY:
            require(r["verified"] == h + "\n", "cache marker")
        else:
            require(r["sealed"] == dict(step=k, head=h, parent=r["parent"]) and
                    r["journal_checked"] is True and
                    (k > 3549 or r["historical_match"] is True), "seal")
        if k:
            pin(r["parent"])
        if k == 2881:
            require(r["parent"] == PINS[2880], "splice")
        save, state = r["snapshot"], r["state"]
        if save is not None or state is not None:
            require(kind != "observation", "unscheduled save")
            pin(save)
            pin(state)
        if r["restart"]:
            require(kind in ("native", "full") and save and pin(r["restart_receipt"]),
                    "unverified restart")
        require(type(r["restart"]) is bool, "restart flag")
        out[k] = Record(k, h, pin(r["observation"]), save, state, r["restart"])
    for r in catalog["records"]:
        prev = out.get(r["k"] - 1)
        if prev:
            require(r["parent"] == prev.manifest, "broken chain")
    return out
