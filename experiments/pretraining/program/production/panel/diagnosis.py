"""RQ52 descriptive diagnostics only. No confirmatory test, inference of use or reranking."""
import torch as t
import binding as b
from joint03 import indices as ar,check

def eligible(blind):
    return ((ar(1536)%4!=3)[None,:]&
            ~(ar(1536)[None,:,None]==blind[:,None,:]).any(-1))

def responses(r,old):
    # [surface, predicate, site, layer, unit]. RMS is the uncentered N64 scale.
    x=r["product"]
    scale=old["P"]["stats"][1].sqrt().clamp_min(1e-6)
    e=b.contrasts(x)
    s=e["selectivity"]/scale
    check(t.isfinite(s).all(),"normalized effect")
    return s,e,scale

def nominate(result,old,blind):
    # Single locked site/layer/unit and population direction. No access to packs 2/3.
    design=t.stack([responses(result[k],old)[0] for k in ("0","1")])
    m=eligible(blind)
    mean=design.mean((0,1,2))
    score=mean.abs().masked_fill(~m,-1)
    score[:2]=-1
    index=score.flatten().argmax()
    site=index//24576
    layer=index//1536%16
    unit=index%1536
    sign=mean[site,layer,unit].sign()
    pop=mean[site,layer].masked_fill(~m[layer],0)
    norm=pop.norm()
    return dict(site=site,layer=layer,unit=unit,sign=sign,
                direction=pop/norm.clamp_min(1e-12),resolved=norm>1e-12)

def summarize(result,old,blind,locked):
    m=eligible(blind)
    site,layer,unit=[locked[k] for k in ("site","layer","unit")]
    sign=locked["sign"]
    out={"nomination":locked,"eligible_per_layer":m.sum(1)}
    all_hits=[]
    for i in range(4):
        r=result[str(i)]
        x,e,scale=responses(r,old)
        # Selection and readout are distinct. Save every pole and shortcut in the nested receipt.
        def at(y): return y[:,:,site,layer,unit]
        def project(y): return (y[:,:,site,layer]*locked["direction"]).sum(-1)
        signal=at(x)*sign
        nuisance=t.stack([at(e[k]/scale).abs() for k in ("first_slot","answer_prior")]).amax(0)
        hit=(signal>.10)&(signal>nuisance)&locked["resolved"]
        all_hits.append(hit.all())
        y=x[:,:,:,layer].masked_fill(~m[layer],0)
        n=t.linalg.vector_norm(y,dim=-1)
        overlap=(y[:,0]*y[:,1]).sum(-1)/(n[:,0]*n[:,1]).clamp_min(1e-12)
        counts=t.stack([((x>.1)&m).sum(-1),((x<-.1)&m).sum(-1)],-1)
        names=e["name_conflict"]/scale
        ordinal=e["index_conflict"]/scale
        out[str(i)]=dict(signed_raw=at(e["selectivity"]),normalized=at(x),
             name=at(names),ordinal=at(ordinal),nuisance=nuisance,hits=hit,
             projection=project(x),name_projection=project(names),index_projection=project(ordinal),
             both_poles=counts,domain_cosine=overlap,cosine_resolved=n.prod(1)>1e-12,
             prequery_abs=x[:,:,:2].abs().amax(),shortcuts=shortcut(r))
    out["locked_hits"]=t.stack(all_hits)
    return out

def shortcut(r):
    s,d,o,a,rule,k=b.bits(6).T
    gold=a^k^(rule*o)
    first=a^o
    wrong_rule=a^k^((1-rule)*o)
    solver=t.stack([first,1-first,a^k,first^k,a*0,a*0+1,wrong_rule])
    def rates(mask):
        return dict(model=r["win"][mask].float().mean(),
                    rivals=(solver[:,mask]==gold[mask]).float().mean(-1))
    return dict(all=rates(o>=0),conflict=rates(o==1),agree=rates(o==0))
