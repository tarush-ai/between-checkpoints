"""Disposable replay profiling. Complete native Reference verification stays on."""
import time,contextlib,io,json
from pathlib import Path
import torch as t
import historical as h
from bench21 import tick
D='cuda'

def material(tr):
    import instrument
    def load(key):return t.load(io.BytesIO(h.raw(key)),map_location=D,weights_only=True)
    z,d=load('short')['X32sites'],load('deploy')
    assert t.equal(z['ids'][:64],d['monitor']['N'][:64])
    assert t.equal(z['weight'],d['monitor']['weight'])
    excluded=h.doc('design')['units']
    assert len(set(excluded))==26
    mask=t.tensor(h.doc('dataset')['availability'],device=D,dtype=t.bool).reshape(16,1536)
    perm=lambda s:t.randperm(1536,device=D,generator=t.Generator(device=D).manual_seed(s))
    first=perm(61981204)
    a=first[~t.isin(first,t.tensor(excluded,device=D))][0]
    b=perm(61981205)[0]
    panel=instrument.Panel(tr,(z,d['core'],d['monitor']['source'][:64,-1],dict(edits=[int(a),int(b)])))
    # Never interrogate a reserved address. If necessary exercise the same
    # workload on allowed units and withhold the historical byte-parity claim.
    replacements={}
    edits=[]
    occupied={(l,u) for l,u,_ in panel.edits[1:] if bool(mask[l,u])}
    for e in panel.edits:
        if e is None:edits.append(None);continue
        l,u,i=e
        if not bool(mask[l,u]):
            if (l,u) not in replacements:
                r=next(x for x in mask[l].nonzero().flatten().tolist() if (l,x) not in occupied)
                occupied.add((l,r))
                replacements[l,u]=r
            u=replacements[l,u]
        edits.append((l,u,i))
    panel.edits=tuple(edits)
    return panel,len(replacements)
