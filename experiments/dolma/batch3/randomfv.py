from transfer3 import *

choice = max(load("transfer_lock"))
for step in [29052, 29042]:
    m = Decoder(step)
    V = vectors(m)
    out = []
    for j in range(3):
        v = make(V[j], choice[3][j][2])[0]
        p, t = prompts(256, 128, j)
        g = torch.Generator().manual_seed(2021 + j)
        z = torch.stack(
            [
                evaluate(m, p, t, 2, match(v, torch.randn(384, generator=g)))[:, 0]
                for k in range(6)
            ]
        )
        y = torch.tensor(load("transfer" + str(step))[j]["raw"])[:, 3]
        out.append(dict(random=z.mean(1).tolist(), gain=stats(y - z.mean(0))))
    print(step, out, flush=True)
    write("randomfv" + str(step), out)
