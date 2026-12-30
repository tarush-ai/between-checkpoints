"""Separate reads of complete forwards under product lesions. No suffix helper or score helper."""
from text28 import subjects,setup
from lab28 import *
from start28 import bank
def replay(w,x,y,n,block):
    def edit(l,point,p):
        if point=='prod' and l in block:
            p=p.clone()
            p[ar(len(p)),n-1,block[l]]=0
        return p
    z,_=passnet(w,x,edit=edit,grad=False,explicit=True)
    logits=z[ar(len(x)),n-1]@w['ff_out.weight'].T
    correct=logits.gather(1,y)
    zall=logits.logsumexp(1)
    return t.stack([correct[:,0]-zall,correct[:,0]-correct[:,1],correct.logsumexp(1)-zall],1)
def run(item):
    tools=setup()
    text=receipt('text')
    data=prior('bank')['corpus'].long()&65535
    groups=[data[896:1152,:9].clone(),data[1280:1536,:9].clone()]
    # Reconstruct held nuisance rows, fit and calibration excluded.
    out=[];starts=[]
    for k in item['models']:
        w={n:q.double() for n,q in physical(k).items()}
        for s,x in enumerate(groups):
            x[:,8]=tools[0]('.')
            ids,ys,n=subjects(s,x,tools)
            results=[]
            for j in ar(len(ids)).split(64):
                results.append(t.stack([replay(w,ids[j],ys[0,j],n[j],d) for d in ({},{14:705},{15:1501},{14:705,15:1501})]))
            q=t.cat(results,1)
            cost=q[:1]-q[1:]
            means=cost.view(3,-1,2,3).mean(1)
            ref=T([r['response'] for r in text['agreement'] if r['k']==k and r['s']==s and r['l'] in (14,15) and r['p']==0])[:,:,[0,1,3]]
            joint=means[2]-means[0]-means[1]
            out.append(dict(k=k,s=s,n=len(ids),means=means,maxerr=(means[:2]-ref).abs().max(),interaction=joint,
                simultaneous=((cost[0,:,0]<-.001)&(cost[0,:,1]>.02)&(cost[1,:,0]>.001)&(cost[1,:,1]<-.02)).view(-1,2).sum(0)))
        if k==29052:
            sel=receipt('start')['selection']
            for s,x in enumerate(data[128:640].chunk(2)):
                # No zero padding, only the matched strings of lengths one and nine.
                v=x[:,:1];rep=v.expand(-1,9);other=rep.clone();other[:,-2]=(v.flatten()+71)%48000+32
                mixed=t.cat([x[:,1:9],v],1)
                outputs=[]
                for a in [v,rep,other,mixed]:
                    _,m=passnet(w,a,grad=False,explicit=True)
                    outputs.append(t.stack([m[l][2][:,-1,int(sel[j][0])].mean() for j,l in enumerate([3,5,15])]))
                q=t.stack(outputs)
                alt=t.stack([q[0]-q[3],q[1]-q[3],q[1]-q[2]]).T*T(sel)[:,1:].sign()
                original=T([r['contrasts'] for r in receipt('start')['rows'] if r['k']==k and r['split']==s+1])
                starts.append(dict(s=s,contrast=alt,err=(alt-original).abs().max(),passed=(alt>T(sel)[:,1:].abs()/2).all(1)))
    return dict(agreement=out,starts=starts)
