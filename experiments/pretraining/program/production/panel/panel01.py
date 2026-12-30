"""panel-v1. Import-safe, no global precision, device, grad or RNG changes."""
import hashlib
import torch as t

VERSION = 'panel-v1'
HISTORICAL_UNUSED_SLICE = '457b4990c8e660a12de910dca5e800dc4821feefe13a3b644523d6d2b7a9f7fd'
SEAL = 'e7b265adbf082f91b12af24035313bd83bf59aaa51dbe2d545603297239e8930'


def check(x):
    if not x.is_cuda or x.dtype != t.long or x.shape != (160, 2048):
        raise ValueError('verified slice required on CUDA')
    if not ((x >= 0) & (x < 50280)).all():
        raise ValueError('invalid IDs')


def windows(x, lo, hi, width):
    """Return aligned segments, absolute offsets and preceding EOS offsets."""
    a = x[lo:hi].flatten()
    ix = t.arange(a.numel(), device=a.device)
    eos = a == 50279
    doc = t.where(eos, ix, -1).cummax(0).values
    start = ix[:a.numel()-width+1:width]
    end = start + width - 1
    keep = (doc[start] >= 0) & (doc[start] == doc[end]) & (end < doc[-1])
    rows = a.unfold(0, width, width)
    keep &= ((rows != 1) & (rows != 50279)).all(1)
    return rows[keep], start[keep]+lo*2048, doc[start[keep]]+lo*2048


def lane(name, ids, target, foil, docs, offsets, split, span, key=None):
    p, length = len(target), ids.size(1)
    return dict(version=VERSION, generator='panel01', split=split, ids=ids,
                target=target.repeat(2), foil=foil.repeat(2), document=docs,
                offset=offsets, pair=[f'{name}:{i:02d}' for i in range(p)]*2,
                labels=(['intact','broken'] if name=='copy' else ['A','B']),
                valid=t.ones_like(ids, dtype=t.bool), query=length-1, key=key,
                mask='causal_per_row', contrast_span=span, target_span=(length,length+1))


def copying(device, g, n, split, third=0, prefix=24):
    pool = t.randperm(50252, device=device, generator=t.Generator(device=device).manual_seed(61981))
    pool = pool.tensor_split(3)[third] + 2
    repeat = 36-prefix
    a = pool[t.rand((n,len(pool)), generator=g, device=device).topk(37,1).indices]
    base = t.cat((t.full_like(a[:,:1],50279), a[:,:prefix]),1)
    ids = t.cat((base.repeat(2,1), t.cat((a[:,:repeat],a[:,prefix:36]))),1)
    empty = t.full_like(ids[:,0],-1)
    return lane('copy', ids, a[:,repeat], a[:,36], empty, empty, split,
                (prefix+1,37), repeat+1)


def matched(x, g, n, split, lo, hi):
    rows, offsets, docs = windows(x,lo,hi,37)
    ok = ((rows[:,None,35] == rows[:,35]) & (rows[:,None,34] != rows[:,34])
          & (rows[:,None,36] != rows[:,36]) & (docs[:,None] != docs))
    score = t.rand(ok.shape, device=x.device, generator=g).masked_fill_(~ok,-1)
    chosen = []
    for _ in range(n):
        point = score.argmax()
        ab = t.stack((point // len(rows), point % len(rows)))
        chosen.append(ab)
        used = (docs[:,None] == docs[ab]).any(1)
        ok_row = score.flatten()[point].clone()
        if ok_row < 0:
            raise ValueError(f'{split}: insufficient matched documents')
        score.masked_fill_(used[:,None] | used,-1)
    a,b = t.stack(chosen).T
    i = t.cat((a,b))
    return lane('natural',rows[i,:36].contiguous(),rows[a,36],rows[b,36],
                docs[i],offsets[i],split,(0,35))


def build(slice_ids):
    check(slice_ids)
    g = t.Generator(device=slice_ids.device).manual_seed(619801)
    return dict(copy=copying(slice_ids.device,g,16,'core'),
                natural=matched(slice_ids,g,12,'core',16,48))
