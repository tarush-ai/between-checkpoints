from dev import *
import dev

# Score later download groups while the earliest group runs.
for step in sorted(grid[5:], key=lambda i: (grid.index(i) % 5, grid.index(i))):
    tag = "state" + str(step)
    if (D / (tag + ".json")).exists():
        continue
    while not (cache / steps[step]["revision"] / "model.safetensors").exists():
        time.sleep(10)
    torch.manual_seed(41)
    dev.winners = []
    m = Decoder(step)
    print(time.ctime(), step, flush=True)
    ag, raw = agreement(m)
    ind = induction(m)
    loss = natural(m)
    np.savez_compressed(D / (tag + ".npz"), loss=loss, **raw)
    write(tag, dict(agree=ag, ind=ind, loss=ci(loss.mean(1)), point=ci(loss[:, 8])))
    print(time.ctime(), step, ag["order"][0], ind["win"], ci(loss.mean(1)), flush=True)
