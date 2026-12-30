"""Validate the new runner during staging, isolated from the full passes."""

from pathlib import Path
import train_strict as run
from pack import PREFIX, sha

assert sha("tokens.bin") == PREFIX
assert Path.cwd().name == "fixture"
run.OUT = Path("../out")
run.REF = run.OUT / "ReferenceFixture"
run.PLAN["ReferenceFixture"] = (0, 12)
# The first 12 observed updates also have an archived observer byte stream.
run.main("ReferenceFixture")
