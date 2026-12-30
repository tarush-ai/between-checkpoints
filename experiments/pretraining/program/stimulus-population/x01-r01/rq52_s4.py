"""Validate the X32sites panel layout and scorer."""
import hashlib
import io
import json
from pathlib import Path

LAYOUT = "X32sites"
SCORER = "binding-v2"
BINDING = "985e6bd2fcdde470d87c8bc7a5a7fc738cf5eee6acf9cd85c16d64094a066e08"
SOURCE = "851ff4a9d5c502083cac9e5448f57adf677ecf30eaa510eee426058a75643e28"


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def gates(r):
    """Read completed worker predicates. Scientific acceptance remains independent."""
    def yes(xs, n):
        return isinstance(xs, list) and len(xs) == n and all(x is True for x in xs)

    require((r["study"], r["addendum"], r["step"], r["workload"], r["O"]) ==
            ("RMP-X-RQ52-r02", "RMP-X-RQ52-02", 29052, "RMP-X-J03-v1", "synthetic")
            and r["provisional_only"] is True, "wrong study")
    require(set(r["controls"]) == {"C1", "C2"} and len(r["retained"]) == 48
            and all(type(x) is bool for x in r["retained"]) and any(r["retained"])
            and r["singleton_calls"] == 10364 + 4*r["retained"].count(True)
            and sum(r["histogram"].values()) == r["singleton_calls"]
            and sum(int(k)*v for k,v in r["histogram"].items()) == r["tokens"] <= 461504,
            "incomplete endpoint")
    a = r["adapter"]
    require(len(a["site_error"]) == 4 and all(0 <= x <= 1e-4 for x in a["site_error"]),
            "site errors")
    wire = a["wire_W0"][LAYOUT]
    require([k for k,v in wire] == ["legacy","N","stats","D","scores","C","edges","key","evidence"]
            and sum(v for k,v in wire) == 28240096, "wire inventory")
    bands = r["N"]["bands"]
    s = r["screens"]
    return dict(natural=len(bands)==3 and all(yes(row,16) for row in bands),
                lexical=yes(r["L"],4), copy=r["C"] is True,
                lookup=s["lookup_transfer_only"], direct=s["direct"]["screen"],
                third=s["third"]["both"], mapped=s["map_pairs"]["all_checks"],
                dual=s["dual"], hits=r["population"]["locked_hits"],
                reporting=r["B"], sink_overlap=r["sink_overlap"])


def make(root, result_sha, release):
    """Use only authenticated post-custody files. Production admission is separate."""
    import torch as t
    require(t.cuda.is_available() and t.cuda.device_count()==1, "CUDA only")

    def read(name, expected):
        f = Path(root)/name
        require(f.is_file() and not f.is_symlink(), "artifact path")
        data = f.read_bytes()
        require(digest(data)==expected, "artifact identity")
        return data

    r = json.loads(read("result.json", result_sha))
    require(r["release"] == release, "wrong release")
    g = gates(r)
    require(g["natural"] and g["lexical"] and g["copy"], "mandatory anchors failed")

    def load(tag):
        data = read(tag+".pt", r["files"][tag])
        return t.load(io.BytesIO(data), map_location="cuda", weights_only=True)

    z = load("short_batches")[LAYOUT]
    d = load("deployment")
    core = d["core"]
    require(d["version"] == r["workload"] and z["layout"] == LAYOUT
            and z["contract"] == SCORER and z["synthetic"] == "O only", "wrong batch")
    for k, n, start in (("ids",128,160),("options",64,96)):
        require(t.equal(z[k][:n],d["panel"][k][:n])
                and t.equal(z[k][start:],d["panel"][k][start:]), "non-B rows changed")
    require(t.equal(z["weight"],d["panel"]["weight"]), "natural weighting")
    for key,n,m in (("copy",32,37),("natural",24,36)):
        lane = core[key]
        require(lane["ids"].shape == (n,m) and lane["query"] == m-1
                and lane["valid"].all() and lane["split"] == "core", "legacy mismatch")
    require(core["copy"]["key"] == 13, "edge")
    return z, core


def attest(z, core, mode):
    """Callback for reference.Recorder. Canonical ordered mapping includes the actual mode."""
    import torch as t
    require(mode in ("singleton","one","two") and z["layout"] == LAYOUT
            and z["synthetic"] == "O only" and z["contract"] == SCORER, "scope")

    def pin(x):
        if t.is_tensor(x):
            require(x.is_cuda, "CPU panel")
            return [list(x.shape), str(x.dtype),
                    digest(x.detach().contiguous().reshape(-1).view(t.uint8).cpu().numpy().tobytes())]
        if isinstance(x,dict):
            return {k:pin(v) for k,v in x.items()}
        if isinstance(x,(tuple,list)):
            return [pin(v) for v in x]
        return x

    raw = json.dumps([SOURCE,BINDING,mode,pin(z),pin(core)],sort_keys=True,
                     separators=(",",":"),allow_nan=False).encode()
    return digest(raw)


def score(z, P):
    """CUDA postprocessing of one accepted observation, no forward calls or selection."""
    import torch as t
    import binding
    require(z["layout"] == LAYOUT and z["contract"] == SCORER, "wrong scorer")
    y = P["scores"][64:96]
    a = t.cat((P["evidence"].repeat_interleave(4,0), P["key"][:,None],
               P["D"][64:96,None]), dim=1)
    require(y.shape == (32,4) and a.shape == (32,4,16,1536)
            and all(x.is_cuda and x.dtype == t.float32 and t.isfinite(x).all() for x in (y,a))
            and t.equal(y[:,0]-y[:,1],y[:,3]), "invalid B record")
    binding.prefixes(z["ids"][z["b_ix"]],z["ends"])
    return dict(binding.metrics(y,z["gold"]), effects=binding.contrasts(y[:,3]),
                sites=binding.contrasts(a))
