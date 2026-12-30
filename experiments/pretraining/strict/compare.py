import json
from pathlib import Path
import torch
import yaml
from finalcheck import check


def native(a, b):
    for name in ("train.pt", "model.pt", "optim.pt"):

        def load(path):
            data = torch.load(
                path / name, map_location="cpu", weights_only=name != "train.pt"
            )
            if name == "train.pt":
                for key in (
                    "checkpoints",
                    "unsharded_checkpoints",
                    "ephemeral_checkpoints",
                ):
                    data.pop(key, None)
            return data

        check(load(a), load(b), name)
    print("NATIVE EXACT", a, b, flush=True)


def configuration(path, stop, resume):
    expected = yaml.safe_load(Path("H/step12-unsharded/config.yaml").read_text())
    expected["data"]["paths"] = [str(Path("tokens.bin").resolve())]
    expected.update(stop_at=stop, save_folder=str(path.resolve()), load_path=resume)
    check(expected, yaml.safe_load((path / "config.yaml").read_text()), "config")


def differences(a, b, key=""):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(a.keys() | b.keys()):
            yield from differences(a.get(k), b.get(k), key + "/" + k)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            yield from differences(x, y, key + "/" + str(i))
    elif type(a) is not type(b) or a != b:
        yield [key, a, b]


def compare(expected, actual, path):
    if expected != actual:
        diff = list(differences(expected, actual))
        (path / "difference.json").write_text(
            json.dumps(dict(expected=expected, actual=actual, errors=diff))
        )
        raise ValueError(("strict mismatch", actual["step"], diff[:2]))
