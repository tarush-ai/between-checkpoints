from retro26 import *
from second26 import full
def score(c,l,A,B,ids,tuned,jlens):
    h0=hidden(c,l);w=c.w;outputs=[]
    v=c.prod[l][:,ids]
    W=params(w,l)[0][:,ids]
    a=v[:,1].sign()*v[:,0].abs()*W[:,0].norm()/W[:,1].norm()
    delta=t.cat([v[:,:,None]*W.T,a[:,None,None]*W[:,1]],1)
    clean=margin(c,A,B,c.clean)
    for label in ('identity','tuned','JLens','VJP'):
        with t.enable_grad():
            z=h0.detach().requires_grad_(True)
            if label=='identity':out=norm(z,w['ln_f.weight'])
            elif label=='VJP':out=c.suffix(l,z)
            elif label=='tuned':out=translate(tuned,z)
            else:out=translate(jlens,z)
            g,=t.autograd.grad(margin(c,A,B,out).sum(),z)
        damage=(g[:,None]*delta).double().sum(2)
        d=pair(damage)
        outputs.append(t.stack([d[:,0],d[:,0]-d[:,1],d[:,0]-d[:,2],damage[:256,0],damage[256:,0],
                clean[:256],clean[256:],d[:,0]-d[:,3]],1))
    return outputs
def run(item):
    bank=prior('bank');corpus=bank['corpus'].long()&65535
    panels=[prompts(i) for i in [17,18]]
    assert t.cat([prompts(i)[0] for i in range(13,19)]).unique(dim=0).size(0)==3072
    rows=[];check=[]
    for day in item['models']:
        w=physical(day)
        inputs=[(End(w,x),End(w,sh),a,b) for x,sh,a,b in panels]
        cc=End(w,corpus[:64]);mats=[]
        for x in corpus.split(512):
            z,m=passnet(w,x,None,False)
            mats.append(t.stack([z,*[m[l][0]+m[l][3] for l,_,_,_,_ in challenge]]).flatten(1,2))
            del m
        z,*features=t.cat(mats,1)
        for feat,(l,u,r,k,orient) in zip(features,challenge):
            ids=T([u,r,k],I)%1536;assert visible()[l,ids].all()
            jl=jt(cc,l);tuned=affine(feat,z)
            predictions=[]
            for c,sh,a,b in inputs:
                v=score(c,l,a,b,ids,tuned,jl)
                sham=score(sh,l,a,b,ids,tuned,jl)
                predictions.append([criterion(d,e,orient) for d,e in zip(v,sham)])
            for j,(c,sh,a,b) in enumerate(inputs):
                ref=deletion(c,l,ids,a,b);empty=deletion(sh,l,ids,a,b)
                predictions[j].append(criterion(ref,empty,orient))
                ctrl=ids.tolist()
                second=full(w,panels[j],l,*ctrl)
                second_sham=full(w,(sh.ids,None,a,b),l,*ctrl)
                independent=criterion(second,second_sham,orient)
                check.append(t.stack([(second-ref).abs().max(),(second_sham-empty).abs().max(),
                        (independent['passed']!=predictions[j][-1]['passed']).double()]))
            flags=t.stack([t.stack([a['passed'] for a in row]) for row in predictions]).all(0)
            equal=t.stack([t.stack([a['equal'] for a in row]) for row in predictions]).all(0)
            rows.append(dict(address=u,day=day,clean=predictions[0][-1]['clean']&predictions[1][-1]['clean'],
                passes=flags,equal=equal,part=predictions))
        del cc,inputs,features,mats
        print('thresholds',day,flush=True)
    days=T(item['models'],I)
    summary=[]
    for _,u,_,_,_ in challenge:
        r=[x for x in rows if x['address']==u]
        ok=t.stack([x['clean'] for x in r])
        flags=t.stack([x['passes'] for x in r]);eq=t.stack([x['equal'] for x in r])
        truth=flags[:,-1:]
        summary.append(dict(address=u,dates=[days[f] for f in flags.T],qualified=days[ok],
              equal=[days[f] for f in (flags&eq).T],FP=(flags&~truth).sum(0),FN=(~flags&truth).sum(0),TP=(flags&truth).sum(0)))
    return dict(names=['identity','tuned','JLens','VJP','direct'],summary=summary,rows=rows,parity=t.stack(check).amax(0))
