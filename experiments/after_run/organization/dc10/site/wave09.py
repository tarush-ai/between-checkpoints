import os

import math

import torch as t

from experiments.after_run.organization.dc_v1.integration import bindings as b



from experiments.after_run.organization.dc_v1.learning import routes

from experiments.after_run.organization.dc_v1.capture import observer

from experiments.after_run.organization.dc_v1.records.reduce import nx09_controls

def finite(x, shape):
    assert x.device == t.device("cuda:0") and tuple(x.shape)==shape and x.isfinite().all()
    return x

def compare_population(p, obs):
    """One preregistered block, including all physically present addresses.

    Return tensors for a private validator. Uncertain ranks get no inference.
    The shortlist size is announced before either forecast or truth is opened.
    """
    n=1536
    assert len(p["ids"])==len(set(p["ids"]))==n and obs["ids"]==p["ids"]
    assert set(p["tie_order"])==set(range(n)) and len(p["tie_order"])==n
    perm=t.tensor(p["tie_order"],device="cuda",dtype=t.long)
    elig=t.tensor(p["eligible"],device="cuda")
    assert elig.dtype==t.bool and elig.shape==(n,) and elig.any()
    terms=nx09_controls(finite(obs["E"],(96,n)).double(),finite(obs["A2"],(2,n)).double(),
                        finite(obs["writers"],(n,384)).double(),
                        minimum_norm=p["norm_floor"],
                        frozen=t.tensor(p["cutoffs"],device="cuda",dtype=t.double))
    for k in ("U","B","gram","linear_only","forecast","U_error"):
        finite(obs[k],(n,))
        assert (obs[k]>=0).all()
    assert (obs["forecast"]<=1).all()
    use=elig & terms["reliable"]
    count=int(use.sum())
    k=p["shortlist"]
    assert type(k) is int and 0<k<count and count>=10
    def order(x):
        assert x[use].isfinite().all()
        pool=perm[use[perm]]
        return pool[t.argsort(x[pool],stable=True,descending=True)]
    truth=order(obs["U"])
    s=(count+9)//10
    top=truth[:s]
    rest=truth[s:]
    lo=obs["U"]-obs["U_error"]
    hi=obs["U"]+obs["U_error"]
    stable=lo[top].min()>hi[rest].max()
    labels=t.zeros_like(elig)
    labels[top]=True
    models={"quiet":-terms["S"],"activation":terms["S"],"bound":terms["H"],
            "normalized":terms["normalized"],"write":terms["write_energy"],
            "writer":terms["writer_norm"],"forecast":obs["forecast"],
            "B":obs["B"],"gram":obs["gram"],"diagonal":obs["linear_only"]}
    ranks={}
    for key,x in models.items():
        ids=order(x)
        hits=labels[ids[:k]].sum()
        ranks[key]=dict(ids=ids[:k],hits=hits,recall=hits.double()/s,
                        boundary_tie=x[ids[k-1]]==x[ids[k]])
    # Preserve every native hit even if the writer is too small to normalize.
    hit=elig & terms["hit"]
    quiet=use & terms["quiet"]
    # The disjoint native panel is reported at its own size. Equal-k panels
    # use the preregistered binary hit priority followed by the frozen tie order.
    ids=order(hit.double())
    ranks["binary_priority"]=dict(ids=ids[:k],hits=labels[ids[:k]].sum(),
                   recall=labels[ids[:k]].double().sum()/s,
                   boundary_tie=hit[ids[k-1]]==hit[ids[k]])
    return dict(n_common=count,top=top,ranks=ranks,stable=stable,eligible=elig,
                native_hit=hit,inclusive=elig & terms["inclusive"],common=use,
                zero_norm=elig & terms["zero"],unreliable=elig & terms["unreliable"],
                unsupported_energy=elig & ~terms["valid"],raw_common_hits=(labels & hit).sum(),
                misses=use & ~hit,quiet_misses=quiet & ~hit,
                quiet_residual=(labels.double()-obs["forecast"])[quiet],quiet_ids=quiet.nonzero())

def isolated_native_half(x,z,pair,dp,mask,fence):
    """Direct native census oracle for the 60M model.

    Caller retains the clean graph to the final address. Run on a separate
    observer traversal, with no parameter hooks or accumulation into .grad.
    mask selects uses, never a substitute for the loss-source mask.
    """
    shape=(48,2048)
    finite(x,(*shape,384))
    finite(z,tuple(x.shape))
    finite(pair,(*shape,3072))
    finite(dp,tuple(pair.shape))
    assert dp.dtype==pair.dtype and not dp.requires_grad
    assert mask.dtype==t.bool and mask.shape==shape and mask.device==x.device and mask.any()
    out=t.empty(1536,device=x.device,dtype=t.double)
    with t.autocast("cuda",enabled=False):
        active=t.zeros_like(dp)
        for j in range(len(out)):
            if j%16==0:
                fence()
            for column in (j,j+1536):
                active[...,column]=dp[...,column].masked_fill(~mask,0)
            dz=t.autograd.grad(pair,z,active,retain_graph=True)[0]
            u=t.autograd.grad(z,x,dz,retain_graph=True)[0]
            if j==0:
                assert not u[~mask].any()
            out[j]=u.double().square().sum()
            active[...,j]=0
            active[...,j+1536]=0
    return finite(out,(1536,))
