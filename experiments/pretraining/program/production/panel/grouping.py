"""Instrument the registered panel.draw and materialize without changing RNG or exclusions."""
from panel import (Encoder,build,Path,json,raw,panel01,frame,t,ranges,const,j,perm,ar,
                   distinct,check,lists,audit_windows)
from spec import event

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
    # The same complete eligible document can recur across era cells. No retries.
    index=ar(len(sel))
    duplicate=(tag[sel,None]==tag[sel][None,:])&(index[:,None]<index[None,:])
    if duplicate.any():
        pairs=t.nonzero(duplicate)
        event("duplicate_selected_document",split=split,count=len(pairs),
              selections=pairs[:64].tolist(),eras=(sel[pairs[:64]]//(4*96*2048)).tolist())
        raise ValueError("duplicate selected document")
    check(t.unique(tag[sel]).numel()==len(sel),"duplicate selected document")
    check(t.equal(n//(4*96*2048),(ar(128)%64)//8) and
          t.equal(size,half[:64]+half[64:]) and (half>0).all(),"era counts")
    def counts(mask):
        return mask.view(8,-1).sum(1)
    segment=t.stack([counts(f["ok"]),counts(ok),counts(f["ok"]&~ok),
                     counts(ok&f["long"])],1)
    selected=t.stack([((v[:,None]//(4*96*2048))==ar(8)).sum(0) for v in (n,l,h)],1)
    check((selected[:,0]==16).all(),"N per era")
    check((f["left"][sel]//2048==sel//2048).all() and
          (f["right"][sel]//2048==sel//2048).all() and
          (a[f["left"][sel]]==50279).all() and (a[f["right"][sel]]==50279).all(),"EOS witnesses")
    def windows(ix,length):
        return a[ix[:,None]-length+1+ar(length)]
    def address(ix):
        return base[ix//(4*96*2048)]+ix%(4*96*2048)
    origin=t.stack([address(sel),address(f["left"][sel]),address(f["right"][sel]),
                    tag[sel],a[sel],a[sel+1]],1)
    return dict(N=windows(n,32),L=windows(l,32)[:,:31],long=windows(h,128),
                weight=size.float()/size.sum(),wide=half.float()/half.sum(),
                size=size,half=half,source=origin,counts=t.stack([f["bounded"],f["eligible"],
                ok.sum(),in_n.sum()]),tags=tag[sel],all_tags=docs,segments=segment,selected=selected)

def materialize(folder,spec):
    enc=Encoder(folder)
    pub=build(enc,json.loads(Path("public.json").read_bytes()))
    meter=pub["groups"]["meter/base"]
    core_ids=raw(folder,"legacy")
    core=panel01.build(core_ids)
    old=frame(core_ids,enc.special)
    exclude=t.unique(old["tag"][old["ok"]])
    legacy=dict(rows=len(core_ids),eligible=old["eligible"],excluded=len(exclude))
    source={}
    loc=ranges(spec)
    for k,name in enumerate(("monitor","C1","C2")):
        files=[f"{name}-{i}" for i in range(8)]
        data=t.cat([raw(folder,f) for f in files])
        b=draw(data,const([loc[f][0]//2 for f in files]),k,enc.special,exclude)
        exclude=t.unique(t.cat((exclude,b.pop("all_tags"))))
        if k: b["C"]=lists(k)
        source[name]=b
        event("arm",arm=name,segments=b["segments"].tolist(),selection=b["selected"].tolist())
    # Detect shared natural and lexical prefixes across documents and splits.
    hosts=t.cat([x for b in source.values() for x in (b["N"][:,:31],b["L"],b["long"][:,-32:-1])])
    check(t.unique(hosts,dim=0).size(0)==len(hosts),"duplicate prefix")
    tags=t.cat([x["tags"] for x in source.values()])
    check(len(tags)==1056 and len(t.unique(tags))==1056,"cross-arm tags")
    # Exact starts in the inherited 160-row segment. Includes fragments but cannot
    # certify document independence for incomplete legacy rows.
    prior=core_ids.unfold(1,31,1).reshape(-1,31)
    powers=t.full((31,),1000003,dtype=t.long,device="cuda").cumprod(0)
    hits=t.isin(((hosts+1)*powers).sum(1),((prior+1)*powers).sum(1))
    if hits.any():
        event("legacy_prefix_collision",count=int(hits.sum()),rows=ar(len(hosts))[hits][:64].tolist())
        raise ValueError("legacy prefix collision")
    copy_panels=t.cat([source[k]["C"]["ids"][:256,:25] for k in ("C1","C2")])
    check(t.unique(t.cat([copy_panels,core["copy"]["ids"][:16,:25]]),dim=0).size(0)==528,"copy stems")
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
    return dict(panel=z,core=core,legacy_receipt=legacy,source=source,public=pub,units=units,windows=audit_windows(),version=spec["workload"])
