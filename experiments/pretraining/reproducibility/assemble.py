"""Build an isolated launch tree. No downloads, cloud controls, or training."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tarfile

HERE = Path(__file__).resolve().parent
SRC = HERE.parent
E = HERE / "evidence"
REV = "7094aab0448096f4994cae881edbd629d6c2f3de"


def assemble(checkout, out):
    if not __debug__:
        raise RuntimeError("Python assertions required")
    out.mkdir(parents=True, exist_ok=False)
    with (out / "src.tgz").open("xb") as f:
        subprocess.run(
            [
                "git",
                "-C",
                str(checkout),
                "archive",
                "--format=tar.gz",
                REV,
                "LICENSE",
                "README.md",
                "hf_olmo",
                "olmo",
                "olmo_data",
                "pyproject.toml",
                "scripts",
            ],
            stdout=f,
            check=True,
        )
    with tarfile.open(out / "src.tgz") as t:
        assert all(x.isfile() or x.isdir() for x in t)
        h = {
            x.name: hashlib.sha256(t.extractfile(x).read()).hexdigest()
            for x in t
            if x.isfile()
        }
        assert h == json.loads((E / "source-files.json").read_text())
        t.extractall(out)
    (out / "tokenizers").symlink_to("olmo_data/tokenizers")
    for name in [
        "stage.py",
        "parity/isolate.py",
        "verify.py",
        "parity/probe.py",
        "parity/deterministic.py",
        "parity/finalcheck.py",

        "strict/pack.py",
        "strict/compare.py",
        "strict/fixture.py",

    ]:
        shutil.copyfile(SRC / name, out / Path(name).name)
    for name in [
        "audit.json",
        "native.json",
        "reference_check.py",
        "lr-f64le.bin",
        "step-sha256.bin",

    ]:
        shutil.copyfile(HERE / name, out / name)
    shutil.copyfile(E / "manifest.json", out / "manifest.json")
    (out / "H/step12-unsharded").mkdir(parents=True)
    shutil.copyfile(E / "h.yaml", out / "H/step12-unsharded/config.yaml")
    shutil.copyfile(E / "versions.txt", out / "H/versions.txt")
    (out / "H/records.jsonl").write_bytes(
        gzip.decompress((E / "h.jsonl.gz").read_bytes())
    )
    # Keep the original runner immutable. Add comparison hooks only to the generated copy.
    s = (SRC / "strict/train_strict.py").read_text()

    def edit(old, new):
        nonlocal s
        if s.count(old) != 1:
            raise RuntimeError("unexpected runner revision")
        s = s.replace(old, new)

    edit(
        "    start, stop = PLAN[label]",
        """    from reference_check import Verify
    start, stop = PLAN[label]
    golden = Verify(start)""",
    )
    edit(
        "                actual = json.loads(line)",
        "                actual = json.loads(line)\n                golden.row(actual)",
    )
    edit(
        '            if t == 12:\n                native(checkpoint(Path("H"), 12), here)',
        """            if label == "Plain":
                golden.at = t
            golden.boundary(here,t)""",
    )
    edit(
        '    assert sha("tokens.bin") == Path("tokens.sha256").read_text().split()[0]',
        """    expected = golden.audit["sha256"]["tokens.bin"] if label != "ReferenceFixture" else "d75e25f9874fa58a20f0b9d42901d6fae28bffdfbc53624ffc31605f7b38703f"
    assert sha("tokens.bin") == expected == Path("tokens.sha256").read_text().split()[0]""",
    )
    compile(s, "train_strict.py", "exec")
    (out / "train_strict.py").write_text(s)
    print("Verified", len(h), "upstream files. Created", out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("checkout", type=Path)
    p.add_argument("destination", type=Path)
    a = p.parse_args()
    assemble(a.checkout, a.destination)
