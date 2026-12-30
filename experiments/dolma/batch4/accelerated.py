from metal import *
from features import experiment
import dev


class Adapter:
    def __init__(self, m):
        self.m = m

    def __call__(self, x, hook):
        def capture(i, o, y, *args):
            if i in (8, 15):
                hook(i, o, y.cpu(), *args)

        self.m(x.to("mps"), capture)


def features_metal(i, m, f):
    return experiment(Adapter(m), bool(f))


if __name__ == "__main__":
    delta = {}
    for i in (0, 1250, 2500):
        m = load_metal(i)
        for f in [0, 1]:
            a = np.load(D / f"features{f}_{i}.npz")
            b = features_metal(i, m, f)
            err = {
                k: float(abs(a[k] - b[k]).max())
                for k in ["signal", "directions", "diagonal"]
            }
            err["accuracy"] = float(abs(a["acc"].mean(1) - b["acc"].mean(1)).max())
            err["id"] = int(sum(a["identity"] != b["identity"]))
            print(time.ctime(), i, f, err, flush=True)
            assert (
                err["accuracy"] < 0.01 and err["directions"] < 0.003 and err["id"] == 0
            )
            delta[str(i) + "_" + str(f)] = err
    write("feature_check", delta)
    for i in grid:
        while not (cache / steps[i]["revision"] / "model.safetensors").exists():
            time.sleep(10)
        m = load_metal(i)
        for f in [0, 1]:
            p = D / f"features{f}_{i}.npz"
            if not p.exists():
                np.savez_compressed(p, **features_metal(i, m, f))
        print(time.ctime(), "features", i, flush=True)
        tag = "state" + str(i)
        if (D / (tag + ".json")).exists():
            continue
        loss = measure(m, "fresh")
        decoder.device = "cpu"
        torch.manual_seed(41)
        m = Decoder(i)
        dev.winners = [151, 186, 13]
        ag, raw = agreement(m)
        ind = induction(m)
        if not (D / (tag + ".json")).exists():
            np.savez_compressed(D / (tag + ".npz"), loss=loss, **raw)
            write(
                tag,
                dict(agree=ag, ind=ind, loss=ci(loss.mean(1)), point=ci(loss[:, 8])),
            )
        print(time.ctime(), "state", i, flush=True)
