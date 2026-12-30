from core import *


def rotate(x):
    t = x.shape[-2]
    a = torch.outer(
        torch.arange(t, device=device).float(),
        10000 ** (-torch.arange(16, device=device) / 16),
    ).repeat(1, 2)
    return a.cos() * x + a.sin() * torch.cat([-x[..., 16:], x[..., :16]], -1)


def cov(x):
    x = x.permute(1, 0, 2, 3).flatten(1, 2)
    x = x - x.mean(1, keepdim=True)
    return x.transpose(1, 2) @ x


def pr(x):
    return x.diagonal(dim1=-2, dim2=-1).sum(-1).square() / x.square().sum((-1, -2))


def geometry(m, small=False):
    ids = T(np.load("panel.npy")[: 96 if small else 576, :32].astype("int64"))
    out = {}
    prev = None
    old = None

    def tap(i, x, y, p, A, q, k, h, heads):
        nonlocal prev, old

        def w(s):
            return m.layer(i, s)

        O = w("attn_out").T.reshape(12, 32, 384)
        V = w("att_proj")[768:].reshape(12, 32, 384)
        M = O.transpose(1, 2) @ V
        scale = M.norm(dim=(1, 2))
        U = M / scale[:, None, None]
        wr = heads.reshape(len(ids), 32, 12, 32).permute(2, 0, 1, 3)
        writes = (wr.flatten(1, 2) @ O).reshape(12, len(ids), 32, 384)
        if i:
            W, signal, ws = prev
            H = W @ W.transpose(1, 2)
            G = U.transpose(1, 2) @ U
            c2 = H.flatten(1) @ G.flatten(1).T
            var = (
                (H.square().sum((1, 2)) - 1 / 384)[:, None]
                * (G.square().sum((1, 2)) - 1 / 384)[None]
                * 2
                / (383 * 386)
            )
            z = (c2 - 1 / 384) / var.sqrt()
            # Actual V edge, fixed clean RMS denominator and attention, last query.
            a = A[:, :, -1]
            amp = signal[:, :64].norm(dim=-1).mean(-1)
            read = wr[:, :64, -1].norm(dim=-1)
            co = unit(amp) @ unit(read).T
            out[f"map{i}"] = arr(
                torch.stack(
                    [c2, z, ws[:, None].expand_as(z), scale[None].expand_as(z), co]
                )
            )
            for l in range(0, len(ids), 64):
                raw = signal[:, l : l + 64] * rms(x[l : l + 64])[None] * w("attn_norm")
                inp = torch.einsum("brt,wbtd->rwbd", a[l : l + 64], raw)
                vout = (inp.flatten(1, 2) @ V.transpose(1, 2)) @ O
                size = vout.reshape(12, 12, -1, 384).norm(dim=-1)
                base = inp.norm(dim=-1)
                out[f"path{i}_{l}"] = arr(
                    torch.stack(
                        [
                            size,
                            base,
                            size / (base.clamp_min(1e-12) * scale[:, None, None]),
                        ]
                    ).transpose(1, 2)
                )
        prev = U, writes, scale
        for d, t in enumerate([q, k]):
            pc = torch.linalg.eigh(cov(t[:64])).eigenvectors[:, :, -1]
            out[f"pc{i}_{d}"] = arr(pc)
            for rr, u in enumerate([t, rotate(t)]):
                blocks = (
                    u[64:].reshape(-1, 32, 12, 32, 32).transpose(1, 2).flatten(2, 3)
                )
                blocks = blocks - blocks.mean(2, keepdim=True)
                out[f"pr{i}_{d}_{rr}"] = arr(pr(blocks.transpose(-1, -2) @ blocks))
            vec = t[:, :, -1:] if not d else t
            coef = (vec * pc[None, :, None]).sum(-1, keepdim=True)
            tv = []
            for direction in [pc[None, :, None], unit(torch.randn_like(vec))]:
                # Rotate the whole query sequence so absolute position is preserved.
                if d:
                    q1, k1 = rotate(q)[:, :, -1:], rotate(k - coef * direction)
                else:
                    q1, k1 = (
                        rotate(q)[:, :, -1:]
                        - rotate((coef * direction).expand_as(q))[:, :, -1:],
                        rotate(k),
                    )
                att = ((q1 @ k1.transpose(-1, -2)) / math.sqrt(32)).softmax(-1)
                tv.append((att - A[:, :, -1:]).abs().sum(-1).squeeze(-1) * 0.5)
            out[f"tv{i}_{d}"] = arr(torch.stack(tv))

    m(ids, tap)
    return out
