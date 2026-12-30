"""Materialize public Q52 strata on CUDA. Private O is always synthetic."""
from pathlib import Path
import json
import torch as t
import joint03 as j
from joint03 import check, indices as ar, const
from public_bpe import Encoder, build
import panel01

def ranges(spec):
    table={"legacy":tuple(spec["ranges"]["legacy"][:2])}
    f=spec["frame"]
    for k,d in f["arm_offsets"].items():
        for i,s in enumerate(f["starts"]):
            table[f"{k}-{i}"]=(s+d,f["bytes_each"])
    return {k:(s*393216,n) for k,(s,n) in table.items()}

def raw(folder,key):
    x=t.frombuffer(bytearray((folder/key).read_bytes()),dtype=t.int16).to("cuda")
    x=(x.long()&65535).reshape(-1,2048)
    check((x<50280).all(),"packed ID")
    return x

def perm(n,g):
    return t.randperm(n,device="cuda",generator=g)

def distinct(ix,tags):
    v=tags[ix]
    o=v.argsort(stable=True)
    return ix[o[t.cat([v.new_ones(1,dtype=t.bool),v[o].diff()!=0])]]

def frame(x,special):
    # Complete EOS-bounded documents inside one 2048-position span only.
    a=x.flatten()
    i=ar(len(a))
    eos=x==50279
    left=t.where(eos,i.view_as(x),-1).cummax(1).values.flatten()
    right=t.where(eos,i.view_as(x),len(a)).flip(1).cummin(1).values.flip(1).flatten()
    pos=i-left
    clean=i-t.where(t.isin(a,special),i,-1).cummax(0).values
    bounded=(left>=0)&(right<len(a))&(pos>0)&(i+1<right)
    ok=bounded&(clean>=32)&(clean.roll(-1)>=33)
    # Conservative whole-document fingerprint. Collisions join/exclude documents.
    powers=t.full((2048,),1000003,dtype=t.long,device="cuda").cumprod(0)
    acc=((a+1)*powers[pos.clamp(0,2047)]).cumsum(0)
    tag=acc[(right-1).clamp_min(0)]-acc[left.clamp_min(0)]
    return dict(a=a,tag=tag,left=left,right=right,ok=ok,long=ok&(clean>=128)&(pos>=128),
                bounded=bounded.sum(),eligible=ok.sum())

def draw(x,base,split,special,exclude):
    f=frame(x,special)
    a=f["a"]
    tag=f["tag"]
    ok=f["ok"]&~t.isin(tag,exclude)
    g=j.gen(2000+split)
    # Assign entire document clusters to N, lexical hosts and the long audit.
    docs,inv=t.unique(tag[ok],return_inverse=True)
    ii=t.where(ok)[0]
    assignment=t.randint(0,4,(len(docs),),generator=g,device="cuda")[inv]
    in_n=assignment<2
    bucket=t.randint(0,16,(len(docs),),generator=g,device="cuda")[inv]
    shard=(ii//(4*96*2048))
    keys=shard*16+bucket
    first=[]; second=[]; sizes=[]; both=[]
    for cell in range(64):
        pool=ii[in_n&(keys//2==cell)]
        check(len(pool)>0,"empty N cell")
        # Select one uniform address, then independently sample the other half.
        side=keys[in_n&(keys//2==cell)]%2
        j1=t.randint(len(pool),(1,),generator=g,device="cuda")
        other=pool[side!=side[j1]]
        check(len(other)>0,"empty N half")
        first.append(pool[j1])
        second.append(other[t.randint(len(other),(1,),generator=g,device="cuda")])
        sizes.append(len(pool)); both.append([len(pool)-len(other),len(other)])
    n=t.cat(first+second)
    size=const(sizes)
    half=const(both).T.flatten()
    ix=ii[assignment==2]
    z=distinct(ix[perm(len(ix),g)],tag)
    need=32 if split==0 else 128
    check(len(z)>=need,"L support")
    l=z[perm(len(z),g)[:need]]
    ix=ii[(assignment==3)&f["long"][ii]]
    z=distinct(ix[perm(len(ix),g)],tag)
    check(len(z)>=128,"long reference")
    h=z[perm(len(z),g)[:128]]
    sel=t.cat([n,l,h])
    check(t.unique(tag[sel]).numel()==len(sel),"duplicate selected document")
    def windows(ix,length):
        return a[ix[:,None]-length+1+ar(length)]
    def address(ix):
        return base[ix//(4*96*2048)]+ix%(4*96*2048)
    origin=t.stack([address(sel),address(f["left"][sel]),address(f["right"][sel]),
                    tag[sel],a[sel],a[sel+1]],1)
    return dict(N=windows(n,32),L=windows(l,32)[:,:31],long=windows(h,128),
                weight=size.float()/size.sum(),wide=half.float()/half.sum(),
                size=size,half=half,source=origin,counts=t.stack([f["bounded"],f["eligible"],
                ok.sum(),in_n.sum()]),tags=tag[sel],all_tags=docs)

def lists(split):
    # Fresh independent lists, no use of a reserved vocabulary third or seal.
    g=j.gen(6000+split)
    a=t.cat([t.rand((32,50252),generator=g,dtype=t.float64,device="cuda")
             .topk(38,1).indices+2 for _ in range(8)])
    stem=t.cat((t.full_like(a[:,:1],50279),a[:,:24]),1)
    return dict(ids=t.cat([t.cat([stem,b],1) for b in [a[:,:12],a[:,24:36]]]),
                target=a[:,12].repeat(2),foil=a[:,36].repeat(2))

def audit_windows(warning=None,valid=None):
    """Zero-based block j contains accepted updates 32*j+1..32*j+32."""
    blocks=ar(29052//32)
    thirds=(blocks*3)//len(blocks)
    out={}
    def sample(tag,mask,seed):
        g=t.Generator(device="cuda").manual_seed(seed)
        for i in range(3):
            b=blocks[mask&(thirds==i)]
            out[f"{tag}{i}"]=(len(b),b[perm(len(b),g)[:4]])
    sample("blind",blocks>=0,620401)
    if warning is not None:
        check(warning.is_cuda and valid.is_cuda and warning.shape==valid.shape==(29052,)
              and warning.dtype==valid.dtype==t.bool,"window flags")
        ok=valid[:len(blocks)*32].view(-1,32).all(1)
        hit=warning[:len(blocks)*32].view(-1,32).any(1)
        sample("quiet",ok&~hit,620402)
        sample("flag",ok&hit,620402)
        sample("missing",~ok,620402)
    out["terminal"]=(len(blocks)*32+1,29052)
    return out

def materialize(folder,spec):
    enc=Encoder(folder)
    pub=build(enc,json.loads(Path("public.json").read_bytes()))
    meter=pub["groups"]["meter/base"]
    core_ids=raw(folder,"legacy")
    core=panel01.build(core_ids)
    old=frame(core_ids,enc.special)
    exclude=t.unique(old["tag"][old["ok"]])
    source={}
    loc=ranges(spec)
    for k,name in enumerate(("monitor","C1","C2")):
        files=[f"{name}-{i}" for i in range(8)]
        data=t.cat([raw(folder,f) for f in files])
        b=draw(data,const([loc[f][0]//2 for f in files]),k,enc.special,exclude)
        exclude=t.unique(t.cat((exclude,b.pop("all_tags"))))
        if k: b["C"]=lists(k)
        source[name]=b
    # Detect shared natural and lexical prefixes across documents and splits.
    hosts=t.cat([x for b in source.values() for x in (b["N"][:,:31],b["L"],b["long"][:,-32:-1])])
    check(t.unique(hosts,dim=0).size(0)==len(hosts),"duplicate prefix")
    m=source["monitor"]
    z=j.fixture()
    z["ids"][:64]=m["N"][:64]
    z["weight"]=m["weight"]
    z["ids"][64:128],z["options"][:64]=j.lexical(m["L"])
    z["ids"][128:160]=meter["ids"][:,:32]
    z["options"][64:96]=meter["options"]
    z["synthetic"]="O only"
    j.verify_panel(z)
    check(t.equal(z["ids"][128:160],pub["groups"]["meter/base"]["ids"][:,:32]),"meter")
    check(t.equal(z["ids"][160:],j.fixture()["ids"][160:]),"synthetic O")
    units=t.stack([perm(1536,t.Generator(device="cuda").manual_seed(620300+i))[:64] for i in range(16)])
    # Archive private, never put materialized data or row lineage in source control.
    return dict(panel=z,core=core,source=source,public=pub,units=units,windows=audit_windows(),version=spec["workload"])
