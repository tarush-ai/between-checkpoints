from port29 import *
def decoder(w,z):
    D=(z[:,:,0]-z[:,:,1]).mean(0)/2
    center=z.mean((0,1,2))
    # Separate nuisance fits. No mixture outcomes in decoder fitting.
    def train(z):
        X=(z-center).reshape(-1,384)
        Y=t.eye(N,device=D.device,dtype=F)[:,None,:]*T([1.,-1.])[None,:,None]
        Y=Y.expand(len(z),-1,-1,-1).reshape(-1,N)
        G=X.T@X
        return t.linalg.solve(G+t.eye(384,device=D.device,dtype=F)*.01*G.diag().mean(),X.T@Y)
    ridge=train(z)
    proto=z.mean(0)
    u=t.linalg.qr(t.randn((384,384),device=D.device,dtype=F,generator=gen(291250)))[0]
    half=u[:,:192]@u[:,:192].T
    perm=at(N,291252)
    def read(X):
        x=(X-center).reshape(-1,384)
        # Prototype RBF decoder, same 384 inputs, no oracle pair-specific centering.
        sim=-(t.cdist(x,(z-center).reshape(-1,384)).square().view(len(x),len(z),N,2))
        score=(sim/D.square().sum(1).mean()).logsumexp(1)
        lin=x@ridge
        out=t.stack([lin,score[:,:,0]-score[:,:,1],lin[:,perm],x@half@ridge,x@D.T])
        return out.reshape(5,*X.shape[:2],N)
    fit1=train(z[:2]);fit2=train(z[2:])
    a=fit1.abs().topk(16,dim=0).indices;b=fit2.abs().topk(16,dim=0).indices
    overlap=(a[:,None]==b[None]).any(1).sum(0)
    return D,read,overlap
def ranktest(rank,fail,edges):
    # AUC on an equal-degree graph. Drop all edges incident to each endpoint in turn.
    good=~fail
    signs=rank[:,:,None]-rank[:,None,:]
    h=(signs.sign()+1)/2
    pair=fail[:,None]&good[None]
    assert pair.any()
    auc=(h*pair).sum((1,2))/pair.sum()
    delta=h[:1]-h[1:]
    keep=~(ar(N)[:,None,None]==edges[None]).any(2)
    def jack(k):
        v=k.double()
        num=((v@(delta*pair))*v[None]).sum(2)
        den=(v@fail.double())*(v@good.double())
        j=num/den
        return ((len(k)-1)*j.var(1,unbiased=False)).sqrt()
    blocks=ar(N)//8
    remove=~(ar((N+7)//8)[:,None,None]==blocks[edges][None]).any(-1)
    # One edge less in the last cluster makes the block check approximate.
    se=t.maximum(jack(keep),jack(remove))
    diff=auc[0]-auc[1:]
    return dict(auc=auc,diff=diff,se=se,lo=diff-6*se,hi=diff+6*se)
def run(item):
    pre=receipt('pre')
    assert h.sha(code().cpu().numpy().tobytes())==pre['code_sha']
    results=[]
    for k in item['models']:
        w=physical(k)
        z=learn(w);D0,read,overlap=decoder(w,z)
        O=axes(w)
        for j in [1,2]:
            ids=cycle(j);assert t.equal(ids,T(pre['graph'][j-1],I))
            length=12 if j==1 else 8
            solo,s=view(w,ar(N)[:,None],length,291300+j)
            m0=margins(w,solo,ar(N)[:,None])*s
            reports=[]
            for n in [2,3]:
                features=ids[:,:n]
                X,S=view(w,features,length,291350+10*j+n)
                native=margins(w,X,features)
                passes=(native*S>.02)
                per=passes.all(1)
                pred=read(X)
                models=pred.gather(-1,features[:,None].expand(-1,len(S),-1)[None].expand(5,-1,-1,-1))*S
                # Independent sign read with no graph identities in the decoder input.
                decoder_hits=(models>0).all((2,3)).sum(1)
                R=X.mean(1,True)
                hhat=t.einsum("nbd,bk->nkd",X,S)/len(S)
                reconstruction=t.einsum('bk,nkd->nbd',S,D0[features])
                resid=(X-R-reconstruction).norm(dim=2)/(X-R).norm(dim=2).clamp_min(1e-12)
                # An unconstrained within-mixture fit is deliberately in-sample.
                upper=((t.einsum('nbd,nkd->nbk',X-R,hhat)*S)>0).all((1,2))
                # Transport a frozen single-feature write. Score native requested and spared contrasts.
                selective=[];flips=[];spill=[];chance=[]
                for i in range(n):
                    step=-2*S[:,i,None]*D0[features[:,i],None]
                    a=margins(w,X+step,features)
                    wrong=margins(w,X+step.roll(23,0),features)
                    hit=a[:,:,i]*S[:,i]<-.02
                    side=(a-native).abs()[:,:,ar(n)!=i].amax(-1)
                    selective.append((hit&(side<=.01)).all(1))
                    flips.append(hit.double().mean())
                    spill.append(side.median())
                    chance.append((wrong[:,:,i]*S[:,i]<-.02).double().mean())
                eligible=t.ones(N,device=X.device,dtype=I)
                eligible.scatter_reduce_(0,features.flatten(),per.flatten().long(),reduce='amin')
                winner=t.stack(selective,1)
                alluse=t.ones_like(eligible)
                alluse.scatter_reduce_(0,features.flatten(),(per&winner).flatten().long(),reduce='amin')
                sparse=(pred[0].abs().topk(n,dim=-1).indices[:,:,:,None]==features[:,None,None,:]).any(-1).all(-1)
                rec=dict(n=n,count=len(X),native=per.all(1).sum(),by_role=per.sum(0),features=eligible.sum(),
                  pass_rate=passes.double().mean(),decoders=decoder_hits,upper=upper.sum(),selective=winner.all(1).sum(),
                  usable=alluse.sum(),recovery=sparse.sum(),opportunities=sparse.numel(),rank=t.linalg.matrix_rank((X-R).flatten(0,1)),
                  flip=t.stack(flips),random=t.stack(chance),spill=t.stack(spill),residual=quant(resid.flatten()),
                  margin=quant((native*S).flatten()))
                if n==2 and k==29052:
                    forecast=pre['predictions'][j-1]
                    score=T(forecast['rank']);fail=~per.all(1)
                    pred0=T(forecast['signed'])
                    # Full native target log probability with B positive versus negative at fixed A positive.
                    y=code()[features[:,0],0]
                    def loss(z):
                        q=norm(z,w['ln_f.weight'].double())
                        lp=(q@w['ff_out.weight'].double().T).log_softmax(1)
                        return -lp.gather(1,y[:,None]).squeeze(1)
                    effect=loss(X[:,0])-loss(X[:,2])
                    victim=(native*S).amin(1).argmin(1)
                    rec.update(ranking=ranktest(score,fail,features),positive=fail.sum(),
                         sign=((pred0*effect)>0).sum(),victim=((T(forecast['victim'],I)==victim)&fail).sum(),
                         worst_failure=fail[forecast['top']],signed_change=quant(effect))
                reports.append(rec)
            results.append(dict(k=k,split=j,solo=(m0>.02).all((1,2)).sum(),solo_acc=(m0>0).double().mean(0),
                   low=quant(m0.flatten()),replication=quant(overlap),mixtures=reports))
        print(k,tick(),flush=True)
    return dict(rows=results)
