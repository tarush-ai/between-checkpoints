from panel import *
from replay import Last


class Live(Last):
    def run5(self, start=0, x=None, edit=None):
        if x is None:
            x = self.layers[start][0]
        if start == 16:
            return x
        n = len(x)
        r = n // self.n
        for i in range(start, 16):
            w = lambda k: self.m.layer(i, k)
            _, K, V = self.layers[i]
            q, k, v = [
                u.reshape(n, 12, 1, 32)
                for u in F.linear(x * rms(x) * w("attn_norm"), w("att_proj")).chunk(
                    3, -1
                )
            ]
            score = torch.cat(
                [
                    (
                        self.rot(q).reshape(r, self.n, 12, 1, 32)
                        @ K[:, :, :-1].transpose(2, 3)
                    ).flatten(0, 1),
                    (q * k).sum(-1, True),
                ],
                3,
            ) / math.sqrt(32)
            a = (
                score.reshape(r, self.n, 12, 1, -1)
                .masked_fill(~self.mask[None, :, None, None, :], -torch.inf)
                .softmax(-1)
            )
            y = (
                (a[..., :-1] @ V[:, :, :-1]).flatten(0, 1)
                + a[..., -1:].flatten(0, 1) * v
            ).reshape(n, 384)
            if edit:
                y = edit(12 * i, y, False)
            h = x + F.linear(y, w("attn_out"))
            u, g = F.linear(h * rms(h) * w("ff_norm"), w("ff_proj")).chunk(2, -1)
            p = u * F.silu(g)
            if edit:
                p = edit(192 + i, p, True)
            x = h + F.linear(p, w("ff_out"))
        return x

    def states(self):
        torch.testing.assert_close(self.run5(), self.out, atol=0.002, rtol=0.001)
        return torch.stack([a[0] for a in self.layers] + [self.out])


def unit(x):
    return F.normalize(x, dim=-1)


def js(x, y):
    a = x.double().log_softmax(-1)
    b = y.double().log_softmax(-1)
    c = torch.logaddexp(a, b) - math.log(2)
    return ((a.exp() * (a - c) + b.exp() * (b - c)).sum(-1) / 2).float()


def drift(m, X, seed=514):
    l = Live(m, X.tolist())
    s = l.states()
    base = m.logits(l.out)
    torch.manual_seed(seed)
    out = []
    for i in range(16):
        d = s[i] - s[i + 1]
        a = s[i].norm(dim=-1, keepdim=True)
        dirs = (
            torch.stack([unit(d), unit(torch.randn_like(d)), unit(torch.randn_like(d))])
            * a
        )
        changes = torch.cat(
            [
                d[None],
                (
                    dirs[:, None] * torch.tensor([0.05, 0.1, 0.2])[None, :, None, None]
                ).flatten(0, 1),
            ]
        )
        z = l.run5(i + 1, (s[i + 1] + changes).flatten(0, 1)).view(10, len(X), 384)
        out.append(
            torch.stack(
                [js(base, m.logits(v)) for v in z] + [(d.norm(dim=-1) / a[:, 0])]
            )
        )
    return base, torch.stack(out)
