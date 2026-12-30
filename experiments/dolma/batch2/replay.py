from base import *


class Last:
    def __init__(self, m, ids):
        self.m = m
        self.n = len(ids)
        self.layers = []
        self.act = []
        n = self.n
        t = max(map(len, ids))
        b = torch.tensor([[0] * (t - len(a)) + list(a) for a in ids])
        self.b = b
        self.mask = (
            torch.arange(t)[None, :] >= (t - torch.tensor(list(map(len, ids))))[:, None]
        )
        f = torch.outer(
            torch.arange(t).float(), 10000 ** (-torch.arange(16) / 16)
        ).repeat(1, 2)
        self.cos = f.cos()
        self.sin = f.sin()
        x = m.w["wte.weight"][b]
        self.x = x[:, -1]
        for i in range(16):
            w = lambda k: m.layer(i, k)
            q, k, v = [
                u.view(n, t, 12, 32).transpose(1, 2)
                for u in F.linear(x * rms(x) * w("attn_norm"), w("att_proj")).chunk(
                    3, -1
                )
            ]
            q = self.rot(q)
            k = self.rot(k)
            self.layers.append((x[:, -1].clone(), k, v))
            mask = (
                self.mask[:, None, None, :] & torch.ones(t, t, dtype=torch.bool).tril()
            )
            y = (
                F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
                .transpose(1, 2)
                .reshape_as(x)
            )
            h = x + F.linear(y, w("attn_out"))
            up, g = F.linear(h * rms(h) * w("ff_norm"), w("ff_proj")).chunk(2, -1)
            p = up * F.silu(g)
            self.act.append(p[:, -1].clone())
            x = h + F.linear(p, w("ff_out"))
        self.out = x[:, -1]
        self.act = torch.stack(self.act, 1)
        ref = m(torch.tensor([list(ids[0])]))[:, -1]
        torch.testing.assert_close(ref, self.out[:1], atol=0.002, rtol=0.001)

    def rot(self, y):
        return (
            y * self.cos[-y.size(-2) :]
            + torch.cat([-y[..., 16:], y[..., :16]], -1) * self.sin[-y.size(-2) :]
        )

    def run(self, ix, edit, start=0, grad=False):
        x = self.layers[start][0][ix].requires_grad_(grad)
        ps = []
        for i in range(start, 16):
            w = lambda k: self.m.layer(i, k)
            _, K, V = self.layers[i]
            q, k, v = [
                u.view(len(ix), 12, 1, 32)
                for u in F.linear(x * rms(x) * w("attn_norm"), w("att_proj")).chunk(
                    3, -1
                )
            ]
            score = torch.cat(
                [self.rot(q) @ K[ix, :, :-1].transpose(2, 3), (q * k).sum(-1, True)], 3
            ) / math.sqrt(32)
            A = score.masked_fill(~self.mask[ix, None, None, :], -torch.inf).softmax(3)
            h = x + F.linear(
                (A[:, :, :, :-1] @ V[ix, :, :-1] + A[:, :, :, -1:] * v).reshape(
                    len(ix), 384
                ),
                w("attn_out"),
            )
            up, g = F.linear(h * rms(h) * w("ff_norm"), w("ff_proj")).chunk(2, -1)
            p = up * F.silu(g)
            ps.append(p)
            x = h + F.linear(edit(i, p), w("ff_out"))
        return x, ps

    def check(self):
        z = self.run(torch.arange(self.n), lambda i, p: p)[0]
        torch.testing.assert_close(z, self.out, atol=0.002, rtol=0.001)
