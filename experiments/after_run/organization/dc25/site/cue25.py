from action25 import *
def prompts(lag,split):
    n=128 if split==0 else 256
    q=t.rand(n,48000,device=D,generator=gen(256000+lag*20+split)).topk(64,dim=1).indices+32
    b=t.cat([t.full_like(q[:,:1],50279),q[:,:lag],q[:,:10]],1)
    a=b.clone();b[:,11]=q[:,50]
    sham=t.cat([a,b]);sham[:,-10:]=q[:,51:61].repeat(2,1)
    p=dict(x=t.cat([a,b]),target=q[:,10],foil=q[:,50],sign=t.ones_like(q[:,0]))
    return p,dict(p,x=sham)
def profile(w,p,ctrl,tv=True):
    c=End(w,p['x']);n=len(p['sign'])
    lay=ctrl[:,0]//1536
    out=t.empty(len(ctrl),n,11,device=D,dtype=F)
    for l in lay.unique().tolist():
        for r in (lay==l).nonzero().flatten().split(5):
            u,rev=(ctrl[r]%1536).flatten().unique(return_inverse=True)
            z=c.remove(l,u)
            if tv:
                gap,real,choice,var=measures(w,t.cat([c.clean[None],z]),p,True)
                truegap=real;alt=gap-real
                tv0=var[1:][rev[::3]]
            else:
                dif=w['ff_out.weight'][p['target']]-w['ff_out.weight'][p['foil']]
                m=(t.cat([c.clean[None],z])*dif.repeat(2,1)).sum(-1).double()
                truegap=m[:,:n];alt=-m[:,n:]
                tv0=t.zeros(len(r),n,dtype=F,device=D)
            da=(truegap[0]-truegap[1:])[rev].view(len(r),3,n)
            db=(alt[0]-alt[1:])[rev].view(len(r),3,n)
            m=(da+db)*.5
            delta=m[:,0]
            prod=c.prod[l][:,ctrl[r,0]%1536].T
            dose=prod.abs().mean(1)*params(w,l)[0][:,ctrl[r,0]%1536].norm(dim=0)
            def exp(x):return x.expand(len(r),n)
            out[r]=t.stack([delta,delta-m[:,1],delta-m[:,2],da[:,0],db[:,0],exp(truegap[0]),exp(alt[0]),tv0,
                exp(dose[:,None]),prod[:,:n],prod[:,n:]],-1)
    return out
def run(item):
    w=weights(29052);frame=prior('census');summary=h.doc('receiptcensus')
    reveal=h.doc('receiptreveal')
    lag=reveal['blind']['lag']
    p,_=prompts(lag,0)
    c=End(w,p['x']);n=len(p['sign'])
    eligible=visible().flatten().nonzero().flatten()
    layers=eligible//1536
    groups=[]
    def enroll(name,addr,d=lag,age=-1):
        for k in addr:
            k=int(k)
            assert bool(visible().flatten()[k])
            groups.append(dict(arm=name,third=age,address=k,lag=d,ever=bool(frame['ever'][k]),episode=bool(frame['primary'][k])))
    for row in summary['roster']:enroll(row['arm'],row['addresses'],age=row['third'])
    for label in ['blind','baseline']:enroll(label,reveal[label]['arm'],reveal[label]['lag'])
    enroll('prior',h.doc('receiptblind')['nominees'])
    enroll('native',[historic[4]])
    raw=t.frombuffer(bytearray(h.raw('contrast')),dtype=t.float32).cuda().view(-1,23,23521)
    assert len(raw)==49
    score=raw[-1,8].double().abs()
    sign=(t.randint(2,(n,),device=D,generator=gen(256911))*2-1)
    cutoff=[]
    for l in range(16):
        ix=layers==l;v=eligible[ix]
        rank=score[ix].argsort(descending=True,stable=True)
        enroll('near17',[v[rank[16]]])
        cutoff.append(dict(layer=l,sixteen=score[ix][rank[15]],seventeen=score[ix][rank[16]]))
        u=v%1536
        diff=w['ff_out.weight'][p['target']]-w['ff_out.weight'][p['foil']]
        act=c.prod[l][:,u]
        proxy=(act[:n]-act[n:])*(diff@params(w,l)[0][:,u])*.5
        no=~frame['ever'][v]
        if not no.any():continue
        for name,sg in [('mined',1),('shuffled',sign[:,None])]:
            rank=(proxy*sg).mean(0).abs().masked_fill(~no,-1)
            j=rank.argmax()
            enroll(name,[v[j]])
            if name=='mined' and (~no).any():
                rms=act.square().mean(0).sqrt()
                match=(rms-rms[j]).abs().masked_fill(no,t.inf).argmin()
                enroll('screened',[v[match]])
    del c
    choices={};records=[]
    for d in sorted({r['lag'] for r in groups}):
        pos=[i for i,r in enumerate(groups) if r['lag']==d]
        ids=T([groups[i]['address'] for i in pos],I)
        distinct,mapping=ids.unique(return_inverse=True)
        p,_=prompts(d,0)
        c=End(w,p['x'])
        trio,err=controls(c,distinct,256701+d*500)
        val=profile(w,p,trio,False)[:,:,0].mean(1)
        for i,u in enumerate(distinct.tolist()):
            records.append(dict(index=i,lag=d,address=u,match=trio[i,1],random=trio[i,2],distance=err[i],direction=val[i].sign(),c0=val[i]))
        for i,q in zip(pos,mapping.tolist()):groups[i]['index']=q
        choices[d]=dict(trio=trio,residual=err,sign=val.sign())
        del c
    return dict(groups=groups,units=records,ties=cutoff),choices
