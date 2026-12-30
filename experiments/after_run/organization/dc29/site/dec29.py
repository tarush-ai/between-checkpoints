"""Independent SVD instead of normal equations. Repeat sign and native edit screens and rank forecasts."""
from port29 import *
def run(item):
    w=physical(29052)
    z=learn(w)
    x=z.flatten(0,2)
    mean=x.mean(0)
    u,s,vt=t.linalg.svd(x-mean,full_matrices=False)
    lam=.01*s.square().mean()
    # Compute the two signed contributions without a one-hot training matrix.
    rhs=u.view(5,N,2,384).diff(dim=2).squeeze(2).sum(0)
    decoder=-(vt.T*(s/(s.square()+lam)))@rhs.T
    O=w['ff_out.weight'][code()].double();gain=w['ln_f.weight'].double()
    def read(x,idx):
        logits=t.einsum('mki,mnpi->mknp',norm(x,gain),O[idx])
        return logits[:,:,:,0]-logits[:,:,:,1]
    rows=[]
    for j in (1,2):
        i=cycle(j)[:,:2]
        q,b=view(w,i,12 if j==1 else 8,291350+10*j+2)
        native=read(q,i)
        valid=(native*b>.02).all((1,2))
        all_scores=(q-mean)@decoder
        score=all_scores[ar(N)[:,None,None],ar(4)[None,:,None],i[:,None]]
        hit=(score*b>0).all((1,2))
        edit=[];raw=[]
        for f in [0,1]:
            m=z[:,i[:,f],1].mean(0)-z[:,i[:,f],0].mean(0)
            ans=read(q+b[:,f,None]*m[:,None],i)
            flip=(ans[:,:,f]*b[:,f]<-.02)
            raw.append(flip.double().mean())
            edit.append((flip&((ans[:,:,1-f]-native[:,:,1-f]).abs()<=.01)).all(1))
        pred=receipt("pre")['predictions'][j-1]
        rank0=T(pred['rank'])
        edge=rank0[:,~valid,None]-rank0[:,None,valid]
        auc=((edge>0).double()+.5*(edge==0)).mean((1,2))
        r=next(a for a in receipt('cap')['rows'] if a['k']==29052 and a['split']==j)['mixtures'][0]
        assert (hit.sum()==r['decoders'][0])&(valid.sum()==r['native'])
        assert (auc-T(r['ranking']['auc'])).abs().max()<1e-10
        rows.append(dict(j=j,n=len(i),auc=auc,both=(hit&valid).sum(),only_ridge=(hit&~valid).sum(),only_native=(~hit&valid).sum(),
                neither=(~hit&~valid).sum(),toggled=t.stack(raw),selective=t.stack(edit).all(0).sum(),fixed=hit.sum(),native=valid.sum()))
    return dict(rows=rows)
