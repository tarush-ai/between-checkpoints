from dev import *


def assess():
    result = {}
    for s in grid:
        b = np.load(D / f"state{s}.npz")
        w = np.load(D / "state29052.npz")
        y = b["test"]
        train = b["train"]
        labels = np.tile([1.0, -1.0], len(train) // 2)
        shuffle = (
            np.stack(
                [np.random.default_rng(455 + i).permutation(labels) for i in range(256)]
            )
            @ train
        )
        directions = np.vstack(
            [b["native"], b["refit"], w["refit"], w["native"], shuffle]
        )
        directions /= np.linalg.norm(directions, axis=1, keepdims=True)
        p = y @ directions.T
        raw = p.reshape(128, 4, 2, -1)
        z = p - (train.mean(0) @ directions.T)
        cal = z.reshape(128, 4, 2, -1)

        def accuracy(x):
            return ((x * np.array([1, -1])[None, None, :, None]) > 0).mean((1, 2))

        def report(a):
            return dict(
                scores=ci(a[:, :4]),
                delta=ci(a[:, 1:4] - a[:, [0]]),
                null=np.quantile(a[:, 4:].mean(0), [0.025, 0.5, 0.975]),
                vsNull=ci(a[:, :4] - a[:, 4:].mean(1)[:, None]),
            )

        result[s] = dict(
            raw=report(accuracy(raw)),
            centered=report(accuracy(cal)),
            paired=report((raw[:, :, 0] > raw[:, :, 1]).mean(1)),
        )
    write("calibration", result)


if __name__ == "__main__":
    assess()
