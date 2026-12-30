from tokens import *
from lastpos import Cache
vocab={s:i for i,s in enumerate(src('vocab'))}
def make(data,cap):
    labels=[];prompts=[]
    for j,(x,y) in enumerate(data):
        u,v=data[j^1]
        labels.append([vocab[' '+y],vocab[' '+v]])
        if cap:
            seq=[f'Our office is in {x},',f'Today’s forecast for {x},']
            for a,b in [(x,u),('Mavik'+str(j),'Mavik'+str(j^1))]:
                for order in [0,1]:
                    for p,q in [(y,v),(v,y),('unknown','unknown')]:
                        seq.append('Address book\n{}, {}\n{}, {}\n{},'.format(*((b,q,a,p) if order else (a,p,b,q)),a))
        else:
            seq=[f'Dispatch received from {x},',f'Weather bulletin for {x},']
            for kind in [0,1,2]:
                for order in [0,1]:
                    for b,c in [(y,v),(v,y)]:
                        xx,uu=(x,u) if kind==0 else ('Rovik'+str(j),'Rovik'+str(j^1))
                        seq.append('Revised mailing list\n{}, {}\n{}, {}\n{},'.format(*((uu,c,xx,b) if order else (xx,b,uu,c)),xx if kind==1 else x))
        prompts.extend(seq)
    return *encode(prompts),I(labels)
pools=[make(src('us'),False),make(src('capital'),True)]
def experiment(w,pool,cap):
    x,n,Y=pool;m=len(Y)
    L=Cache(w,x,n)
    base=L.live()[0]
    err=agree(base,L.h,.001)
    d=(w['ff_out.weight'][Y[:,0]]-w['ff_out.weight'][Y[:,1]])*w['ln_f.weight']
    gap=lambda v:(oracle.rms(v.view(-1,m,14,384))*d[None,:,None]).sum(-1)
    g=gap(base)[0]
    known=(logits(w,base.view(m,14,384)[:,:2]).argmax(-1)==Y[:,:1]).all(1)
    estimates=dict(prior=g[:,:2].mean(1),known=known.float())
    if not cap:
        score=lambda v,j:(v[...,j]+v[...,j+2]-v[...,j+1]-v[...,j+3])/4
        estimates.update(conflict=-g[:,[3,5]].mean(1),context=score(g,2),novel=score(g,6),copy=score(g,10),specific=score(g,2)-score(g,10))
        key=(x[:,:,None]==Y.repeat_interleave(14,0)[:,None]).any(-1)&(A(len(x))[:,None]%14>=2)&L.context
        sham=key.roll(-1,1)
        assert (key.sum(1)==sham.sum(1)).all()
        gv=gap(L.live(context=L.context&~key))[0];gc=gap(L.live(context=L.context&~sham))[0]
        estimates.update(context_loss=score(gc-gv,2),novel_loss=score(gc-gv,6))
        for i in (7,12):
            def mlp(layer,z):
                if layer!=i:return z
                a=z.reshape(2,m,14,-1);b=a[:,:,0].clone()
                donor=t.stack([b[0,A(m)^1],b[1,(A(m)+2)%m]])
                return (a+(donor-b)[:,:,None]).view_as(z)
            store,ctrl=gap(L.live(i,mlp=mlp,width=2))
            estimates['recall_loss'+str(i)]=(ctrl-store)[:,:2].mean(1)
            estimates['memory_shift'+str(i)]=(ctrl-store)[:,[3,5]].mean(1)
    else:
        bad=(g[:,[3,6]]<0)&known[:,None]
        c=lambda i:g[:,[i,i+3]].mean(1)
        estimates.update(memory=c(4)-c(10),ctx=(c(2)-c(3))*.5,novel=(c(8)-c(9))*.5,conflict=-c(3),failure=bad.float().mean(1))
        for i in (7,12):
            def head(layer,z):
                if layer!=i:return z
                a=z.view(6,m,14,-1).clone()
                for q,s in enumerate([0,2,8]):
                    for side in [0,1]:
                        f=a[2*q+side]
                        f[:,[3,6]]=f[A(m)^side,s,None]
                return a.view_as(z)
            z=gap(L.live(i,head=head,width=6))[:,:,[3,6]]
            rescue=((z>0)&bad).float().mean(2)
            for j,key in enumerate(['prior','supply','novel']):
                estimates[key+str(i)]=rescue[2*j]-rescue[2*j+1]
    return dict(n=m,err=err,measures={name:ci(z.view(-1,2).mean(1),3.5) for name,z in estimates.items()},pairs={name:z.view(-1,2).mean(1) for name,z in estimates.items()})
run(lambda k,w:dict(us=experiment(w,pools[0],False),cap=experiment(w,pools[1],True)))
