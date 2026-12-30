from base import *
import collections

nums = {
    s: {i: enc(s + str(i))[0] for i in range(90001) if len(enc(s + str(i))) == 1}
    for s in ["", " "]
}


def domain(op):
    a = []
    for i in range(301):
        for j in range(301):
            if not j and op == "/":
                continue
            z = {"+": i + j, "-": i - j, "*": i * j, "/": i // max(j, 1)}[op]
            if i in nums[""] and j in nums[""] and z in nums[""]:
                a.append([i, j, z])
    np.random.default_rng(411).shuffle(a)
    return np.array(a)


def prompts(a, op, k):
    s = " " if k else ""
    pre = (
        ""
        if k < 2
        else {
            "+": "17 + 4 = 21\n3 + 8 = 11\n",
            "-": "17 - 4 = 13\n8 - 3 = 5\n",
            "*": "17 * 4 = 68\n3 * 8 = 24\n",
            "/": "16 / 4 = 4\n9 / 3 = 3\n",
        }[op]
    )
    X = torch.tensor([enc(f"{pre}{i}{s}{op}{s}{j}{s}=") for i, j, z in a])
    return X, torch.tensor([nums[s][z] for i, j, z in a])


def screen(m, a, op, k):
    x, y = prompts(a, op, k)
    hits = []
    for b, t in zip(x.split(384), y.split(384)):
        hits.extend((m.logits(m(b)[:, -1]).argmax(1) == t).tolist())
    return a[hits]


if __name__ == "__main__":
    write("integers", nums)
    m = Decoder(29052)
    for op, name in zip("+-*/", ["add", "sub", "mul", "div"]):
        a = domain(op)
        a = a[[z in nums[" "] and j in nums[" "] for i, j, z in a]]
        print(name, len(a), flush=True)
        log = {}
        for k in range(3):
            panel = a[k::3]
            if k == 2:
                panel = panel[:6000]
            tr, te = np.array_split(panel, 2)
            hits = screen(m, tr, op, k)
            log[k] = dict(n=len(tr), hits=hits)
            print(name, k, len(tr), len(hits), flush=True)
            write(name, log)
            if len(hits) >= 100:
                log[k]["test"] = te
                write(name, log)
                break
