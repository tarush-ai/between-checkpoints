from common11 import *
def batch(k):
    ids=t.frombuffer(bytearray(h.raw('ids'+str(k))),dtype=t.int16).cuda().view(96,2048).long()&65535
    m=obs(k)("M").bool()
    assert ids.max()<50280 and t.equal(m,m[:,:1]&(ar(2048)<2047))
    return ids,m
def run(s):
    sys.path.insert(0,str(Path.cwd()))
    import check02 as ck
    rows=[];counts=[];digests=[]
    for k in policy.batches[key]:
        ids,m=batch(k)
        ck.check(k,dict(input=ck.digest(ids),mask=ck.digest(m[:,0])),h.doc('record'+str(k)))
        rows.append(ids)
        counts.append(m.sum())
        digests.append([h.sha(h.raw(prefix+str(k))) for prefix in ['ids','obs','record']])
    x=t.cat(rows)
    # Exact row matches, including within a bank
    _,index=t.unique(x,dim=0,return_inverse=True)
    tab=(index[:,None]==index[None,:]).view(len(rows),96,len(rows),96).sum((1,3))
    off=tab.triu(1)
    legal=T(prior("admit")["legal"],I)
    permitted=set(h.doc("allow"))
    matches=[]
    for step in [0,2500,6250,12500,21250,29052]:
        k=int(legal[(legal-step).abs().argmin()])
        matches.append([step,k,abs(k-step)<=290 and set(range(min(step,k),max(step,k)+1))<=permitted])
    if key=="split2":
        assert h.doc("reportscreen")["fresh"]==policy.fresh
        assert off.sum()==0 and (tab.diagonal()==96).all()
    return dict(counts=counts,duplicates=tab-96*t.eye(len(rows),device=D,dtype=I),disjoint=off.sum()==0,
        receipt=digests,matches=matches,near=legal[(legal<=2800)&(legal%200==0)],origin=0 in permitted,
        scan=legal[(legal%1200==0)|((legal>1800)&(legal<2300)&(legal%40==0))]),{}

