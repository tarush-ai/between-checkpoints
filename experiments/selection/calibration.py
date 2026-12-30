"""Only calibration modes are exposed in this worker."""

from pathlib import Path
import traceback
from manifest import put


def previous(key):
    assert key.isidentifier()
    return Path("..") / key / "out"


def run(mode, args, master, cache, out):
    if mode == "instrument":
        import power, fixtures

        for name, test in [("power", power.plan), ("fixtures", fixtures.suite)]:
            try:
                result = test()
                put(out / (name + ".json"), result)
                print(name, "passed")
            except Exception:
                traceback.print_exc()
        return
    if mode == "banks":
        import banks
        from profiles import qualify

        assets = qualify(cache, previous(args[0]))
        put(out / "assets.json", assets)
        book = banks.suite(assets, cache, out, "calibration", master)
        print({k: r["status"] for k, r in book["banks"].items()})
        put(out / "book.json", book)
        if all(
            book["banks"][k + ".M033"]["status"] == "unsupported"
            for k in ("pilot", "repeat")
        ):
            supported = {
                "models": {n: a for n, a in assets["models"].items() if n != "bhanu98"}
            }
            diagnostic = banks.suite(
                supported, cache, out / "partial", "calibration", master, ("M033",)
            )
            put(out / "partial/book.json", diagnostic)
        return
    from pipeline import execute

    execute(mode, args, master, cache, out)
