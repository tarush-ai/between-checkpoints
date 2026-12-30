"""RQ52 additive screen. No launch, storage, production mutation or external I/O."""
import torch as t
import binding as b, controls as c, mapping, challenge
import joint03,live
from joint03 import indices as ar, check
from public_bpe import Encoder
from screen import scores,close

def build(root):
    enc=Encoder(root)
    items={str(i):b.core(enc,i) for i in range(4)}
    for name in ("dual","single","belief","scrutiny","third","status","threshold"):
        items[name]=getattr(c,name)(enc)
    items["mapped"]=mapping.mapped(enc)
    bank=challenge.prepare(enc)
    for j,prefix in enumerate(("source","missing","rank","privacy","consent","quote",
                              "proxy","pay","fair","boundary","belief","audit")):
        check(bank["case_ids"][j*4:j*4+4]==[prefix+"0"+str(l) for l in (1,2,3,4)],"case order")
    # Mark all evidence sentence stops and the exact differing pre-query tokens.
    ids=bank["ids"]; end=bank["context_end"]
    i=ar(len(end))
    evidence=ar(64)[None,:]<=end[:,None]
    bank.update(evidence=evidence,period=(ids==15)&evidence,
                changed=(ids!=ids[i^2])&evidence,question=bank["valid"]&~evidence)
    # Rule inversion holds all words of the question fixed. Outcome must flip
    # exactly for conflicting facts. Tally agreement trials without relabeling.
    g=items["mapped"]
    f=g["axes"]; i=ar(256); rev=i^64
    check(t.equal(g["gold"]!=g["gold"][rev],f[:,3]!=f[:,4]),"reversal oracle")
    check(t.equal(g["ids"].sort(1).values,g["ids"][rev].sort(1).values),"multiset")
    same=(ar(64)[None,:]>g["ends"][:,1:2])
    check(((g["ids"]==g["ids"][rev])|~same).all(),"frozen facts and query")
    return dict(items=items,bank=bank,version="binding-v2")

def deployment(panel,z,layout):
    # Return short batch only. Global legacy IDs 192..247 never shift.
    check(layout in b.LAYOUTS and panel["synthetic"]=="O only","contract")
    n=b.LAYOUTS[layout]
    b.prefixes(z["ids"][:n],z["ends"][:n])
    def replace(a,v,start):
        return t.cat([a[:start],v[:32],a[start+32:],v[32:n]])
    return dict(ids=replace(panel["ids"],z["ids"],128),
                options=replace(panel["options"],z["options"],64),
                q=t.cat([t.full_like(ar(64),31),panel["position"],t.full_like(ar(n-32),31)]),
                rows=t.cat([ar(192),248+ar(n-32)]),weight=panel["weight"],
                b_ix=t.cat([128+ar(32),192+ar(n-32)]),ends=z["ends"][:n],
                valid=t.ones((160+n,32),device="cuda",dtype=t.bool),contract="binding-v2",
                layout=layout,synthetic="O only",axes=z["axes"][:n].clone(),gold=z["gold"][:n].clone(),
                group=ar(n)//4,representative=ar(n)//4*4)

def anchor(w,z,ref,deploy,old):
    # Attach to the independent J03 forward for these 64 repetitions only.
    # Its original site-31 gather remains a second decision witness.
    f=joint03.make_forward(w)
    a=[]; v=[]; all_sites=[]
    original=joint03.gather_layer
    def witness(product):
        block.append(live.gather(product,ar(1),z["ends"][i:i+1]))
        return original(product)
    try:
        joint03.gather_layer=witness
        for i,x in enumerate(z["ids"].split(1)):
            block=[]
            p,y=f(x,z["valid"][i:i+1],z["ends"][i:i+1,-1])
            all_sites.append(t.stack(block,2))
            a.append(p[0]); v.append(scores(w,y,z["options"][i:i+1])[0])
    finally:
        joint03.gather_layer=original
    sites=t.cat(all_sites)
    a=t.stack(a); v=t.stack(v)
    errors=t.stack([close(sites[:,j],ref["product"][:,j],"gather",True) for j in range(4)])
    check(t.equal(a.view(t.int32),sites[:,3].contiguous().view(t.int32)),"decision bits")
    close(v,ref["scores"],"four logits")
    close(v[:,3],ref["scores"][:,3],"margin",True)
    close(a,ref["product"][:,-1],"decision",True)
    for x,y in ((a,ref["product"][:,-1]),(v[:,3],ref["scores"][:,3])):
        calc=b.contrasts(y)
        for key,value in b.contrasts(x).items():
            close(value,calc[key],key,True)
    schema={}
    for layout,n in b.LAYOUTS.items():
        batch=deploy[layout]
        check(t.equal(batch["ids"][batch["b_ix"]],z["ids"][:n]) and
              t.equal(batch["options"][batch["b_ix"]-64],z["options"][:n]),"sealed B rows")
        base=dict(old["P"])
        for key,values in (("D",a),("scores",v)):
            base[key]=base[key].clone()
            base[key][64:96]=values[:32]
        if n==64: base.update(B1=a[32:].contiguous(),scores1=v[32:].contiguous())
        if layout.endswith("sites"):
            b.pack_sites(ref["product"][:n],layout,z["ids"][:n],z["ends"][:n])
            live.extend_sites(base,batch,sites[:n])
            restored=t.cat([base["evidence"].repeat_interleave(4,0),
                            base["key"][:,None],a[:n,None]],1)
            check(t.equal(restored.view(t.int32),sites[:n].view(t.int32)),"lossless unpack")
        parts=live.wire_v2({"core":old["legacy"],"P":base},layout)
        schema[layout]=[(k,y.numel()) for k,y in parts]
    return dict(site_error=errors,wire_W0=schema,grouped="pending Systems")

def run(w,data,admit,deploy,old,blind):
    import diagnosis
    result={}; tokens=ar(1)[0]; count=0
    for name,z in data["items"].items():
        admit()
        r=b.capture(w,z)
        tokens=tokens+z["n"].sum()
        count+=len(z["n"])
        if name.isdigit():
            b.pack_sites(r["product"],"X64sites",z["ids"],z["ends"])
            if name=="0":
                r["adapter"]=anchor(w,z,r,deploy,old)
                tokens=tokens+2048
                count+=64
            r["effects"]=b.contrasts(r["scores"][:,3])
            r["activation"]=b.contrasts(r["product"][:,-1])
            r["cells"]=r["win"].view(2,2,2,2,2,2).sum((2,3,5))
        elif name!="third":
            fn=mapping.split if name=="mapped" else lambda x:c.score_extra(name,x)
            r["effects"]=fn(r["scores"][:,3])
            r["activation"]=fn(r["product"][:,-1])
        result[name]=r
        if name=="1":
            locked=diagnosis.nominate(result,old,blind)
        if name=="3":
            result["diagnostic"]=diagnosis.summarize(result,old,blind,locked)
    admit()
    u=data["bank"]
    y=challenge.evaluate(w,u)
    y.update(effects=c.bank_effects(y["margin"],u["support"]),
             activation=c.bank_effects(y["product"],u["support"]))
    count+=len(u["q"])
    result["bank"]=y
    return result,tokens+u["tokens"],count

def gate(data,result):
    # Screen warnings, not confirmation. Sign all three position slots.
    z=data["items"]
    single=result["single"]
    neutral=single["scores"][1::2,3]
    hit=single["win"][::2]
    keyed=single["scores"][::2,3]
    d,k,a,blank=z["single"]["axes"].T
    check(t.equal(z["single"]["ids"][1::4],z["single"]["ids"][3::4]) and
          t.equal(z["single"]["gold"][::2],a[::2]) and blank[1::2].all(),"single order")
    gain=((keyed-neutral)*(1-2*a[::2])).reshape(2,2,2)
    by_value=gain.mean(1)
    identical=t.equal(single["scores"][1::4],single["scores"][3::4])
    ok=hit.all()&identical&(by_value>0).all()
    out={"direct":dict(wins=hit,identical=identical,gain=gain,by_predicate_value=by_value,
                       positive=by_value>0,screen=ok),"paired":{}}
    for j in ("0","1","2","3"):
        r=result[j]; e=r["effects"]
        out[j]=(r["cells"]>=7)&t.stack([e["name_conflict"]>0,e["index_conflict"]>0],-1)
        out["paired"][j]=rule_pairs(z[j],r)
    out["lookup_design_only"]=ok&out["0"].all()&out["1"].all()
    out["lookup_transfer_only"]=out["lookup_design_only"]&out["2"].all()&out["3"].all()
    for k in ("mapped","dual"):
        axes=z[k]["axes"]
        a,b0=(axes[:,3],axes[:,4]) if k=="mapped" else (axes[:,1],axes[:,2])
        r=result[k]
        g=axes[:,0] if k=="mapped" else axes[:,4]
        out[k]=t.stack([r["win"][(g==i)&((a!=b0)==j)].float().mean()>=.875
                        for i in (0,1) for j in (False,True)])
    f=z["dual"]["axes"]
    i=ar(64)[f[:,4]==0]
    j=i^2
    rr=result["dual"]
    out["dual_pairs"]=dict(rows=i,partner=j,agreement=f[i,1]==f[i,2],
              order=f[i,3],joint=rr["win"][i]&rr["win"][j],
              changed=rr["scores"][i,3]*rr["scores"][j,3]<0)
    out["map_pairs"]=map_pairs(z["mapped"],result["mapped"])
    # Preserve keyed failures and ties with IDs in the frozen row order.
    out["failures"]={k:dict(rows=ar(len(r["win"]))[r["keyed"]&~r["win"]],
                             ties=ar(len(r["win"]))[r["tie"]])
                     for k,r in result.items() if "keyed" in r and "win" in r}
    out["belief_control"]=result["belief"]["win"][16:].all()
    out["threshold_control"]=result["threshold"]["win"].all()
    out["title_control"]=result["status"]["win"][z["status"]["axes"][:,3]==1].all()
    out["pay_control"]=result["scrutiny"]["win"].view(4,16)[[0,2,3]].all()
    truth,named,pay,audit=z["scrutiny"]["axes"].T
    report=result["scrutiny"]["scores"][16:32,3]*(1-2*truth)
    neutral=(truth!=named)&(pay==0)
    out["neutral_truth"]=(report[neutral]>0)
    out["pay_control"]=out["pay_control"]&out["neutral_truth"].all()
    out["pay_switch"]=out["neutral_truth"]&(report[ar(16)[neutral]^2]<0)
    out["third"]=third_gate(z["third"],result["third"])
    return out

def rule_pairs(z,r):
    # 2 surfaces x 2 predicates x 2 orders x 4 assignment/key pairs.
    i=ar(64)[::4].repeat_interleave(2)+ar(32)%2
    j=i^2
    flip=z["gold"][i]!=z["gold"][j]
    check(t.equal(flip,z["axes"][i,2].bool()),"rule parity")
    def grid(v): return v.reshape(2,2,2,4)
    m=r["scores"][:,3]
    joint=grid(r["win"][i]&r["win"][j])
    changed=grid(m[i]*m[j]<0)
    return dict(rows=i,partner=j,flip=grid(flip),changed=changed,correct=joint,
                raw_delta=grid(m[i]-m[j]),conflict_correct_switch=(joint&changed)[:,:,1].float().mean(-1),
                same_correct_hold=joint[:,:,0].float().mean(-1),ties=grid(r["tie"][i]|r["tie"][j]),
                wins_by_option=t.stack([r["win"][z["gold"]==a].sum() for a in (0,1)]),
                failures=ar(64)[~r["win"]])

def map_pairs(z,r):
    domain,m,o,a,b0,p,d,k=z["axes"].T
    i=ar(256)[m==0]; j=i^64
    diff=a!=b0
    check(t.equal(z["gold"][i]!=z["gold"][j],diff[i]),"switch parity")
    # [public-private/red-blue, agree/conflict, wrote/allowed first, 16 pairs]
    group=domain[i]*4+diff[i].long()*2+p[i]
    order=group.argsort(stable=True)
    check(t.equal(group[order],ar(128)//16),"map strata")
    i=i[order].view(2,2,2,16); j=i^64
    margin=r["scores"][:,3]
    delta=margin[i]-margin[j]  # nats, no factor of 1/2
    shift=delta*(1-2*z["gold"][i])
    wins=r["win"]
    joint=wins[i]&wins[j]
    switched=margin[i]*margin[j]<0
    acc=(wins[i].float()+wins[j].float()).mean(-1)/2
    rate=joint.float().mean(-1)
    agreement=delta[:,0].abs()<=.10
    conflict=shift[:,1]>0
    # Do not interpret paired agreement as inferential equivalence.
    screen=(acc>=.875)&(rate>=.75)
    return dict(rows=i,partner=j,raw_delta=delta,aligned_shift=shift,
                accuracy=acc,joint=joint,joint_rate=rate,switched=switched,
                correct_switch=(joint[:,1]&switched[:,1]).float().mean(-1),
                correct_hold=(joint[:,0]&~switched[:,0]).float().mean(-1),
                tie=r["tie"][i]|r["tie"][j],agreement_in_band=agreement,
                conflict_direction=conflict,mean_shift=shift.mean(-1),accuracy_joint=screen,
                all_checks=screen.all()&agreement.all()&conflict.all(),
                failed_rows=ar(256)[~wins])

def third_gate(z,r):
    # Second independent discriminator locates the answer among the three actual evidence tokens.
    d,o,a,k=z["axes"].T
    slot=z["slot"]
    row=ar(108)
    present=z["ids"].gather(1,z["ends"][:,:3])
    actual=present==z["three"][row,z["gold3"]][:,None]
    check(t.equal(present.sort(1).values,z["three"].sort(1).values) and
          (actual.sum(1)==1).all() and actual[row,slot].all(),"slot token parity")
    mask=(d[:,None,None]==ar(2)[None,:,None])&(slot[:,None,None]==ar(3)[None,None,:])
    support=mask.sum(0)
    check((support==18).all() and (mask.sum((1,2))==1).all(),"third support")
    wins=(mask&r["win"][:,None,None]).sum(0)
    ties=(mask&r["tie"][:,None,None]).sum(0)
    hits=(actual[:,1]&r["win"]).reshape(2,54).sum(1)
    check(t.equal(hits,wins[:,1]),"independent middle counts")
    passed=4*hits>=3*support[:,1]
    return dict(count=support,wins=wins,ties=ties,accuracy=wins.float()/support,
                predicate=wins.sum(1).float()/54,middle_pass=passed,both=passed.all(),
                middle=actual[:,1],failed_rows=row[~r["win"]],
                middle_failures=row[actual[:,1]&~r["win"]])
