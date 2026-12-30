from retro26 import *
from readback26 import receipt
def full(w,doc,l,u,match,rand):
    x,_,a,b=doc
    original=[]
    for ids in ar(len(x)).split(128):
        z,track=passnet(w,x[ids],None,False,True)
        prod=track[l][2][:,-1]
        W=params(w,l)[0]
        coeff=prod[:,match].sign()*prod[:,u].abs()*W[:,u].norm()/W[:,match].norm()
        def gap(v):
            logits=(v[:,-1]@w['ff_out.weight'].T).double()
            return logits[ar(len(ids)),a[ids]]-logits[ar(len(ids)),b[ids]]
        m=[gap(z)]
        del track
        for j in (u,match,rand,-1):
            def kill(k,where,p):
                if k==l and where=='prod':
                    p=p.clone()
                    if j<0:p[:,-1,match]-=coeff
                    else:p[:,-1,j]=0
                return p
            z,_=passnet(w,x[ids],kill,False,True)
            m.append(gap(z))
        original.append(t.stack(m,1))
    gap=t.cat(original);a,b=gap.chunk(2)
    drop=a[:,0:1]-a[:,1:];other=b[:,0:1]-b[:,1:]
    d=(drop+other)*.5
    return t.stack([d[:,0],d[:,0]-d[:,1],d[:,0]-d[:,2],drop[:,0],other[:,0],a[:,0],b[:,0],d[:,0]-d[:,3]],1)
def run(item):
    result=receipt('challenge')
    panels=[prompts(j) for j in (15,16)]
    discrepancies=[];decisions=[];correct=[]
    for k in item['models']:
        w=physical(k)
        for l,u,m,r,sg in challenge:
            old,=[row for row in result['rows'] if row['day']==k and row['address']==u]
            pairs=[]
            for p,ref in zip(panels,old['part']):
                x,sh,a,b=p
                ids=[u%1536,m%1536,r%1536]
                v=full(w,p,l,*ids)
                sham=full(w,(sh,None,a,b),l,*ids)
                mu=v.mean(0);se=v.std(0)/16
                low=sg*mu-5.5*se
                limit=sham[:,0].mean().abs()+5.5*sham[:,0].std()/16
                clean=((v[:,5:7]>0).sum(0)>=192).all()&((mu-5.5*se)[5:7]>.275).all()
                passed=clean&(low[0]>.02)&(low[1:3]>limit.clamp_min(.02)).all()&(low[3:5]>.002).all()
                discrepancies.append(t.stack([(mu-T(ref['mean'])).abs().max(),(se-T(ref['se'])).abs().max(),(limit-ref['limit']).abs()]))
                decisions.append(t.stack([passed!=ref['passed'],clean!=ref['clean'],(low[7]>.02)!=ref['equal']]))
                pairs.append(passed)
            correct.append(t.stack(pairs).all())
        print('full confirmation',k,flush=True)
    return dict(maximum=t.stack(discrepancies).amax(0),disagreements=t.stack(decisions).sum(0),
        passed=t.stack(correct).reshape(len(item['models']),3),n=len(discrepancies))
