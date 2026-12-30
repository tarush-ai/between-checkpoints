from tokens import *
items=src('items')
prompts=src('prompts')
lang=prepared([(p,a) for _,j,i,f,p,a in prompts[:596]])
cue,n=encode([r[4] for r in prompts[596:]])
labels,m=encode([' '+a[0] for a in items['facts']])
assert (m==1).all() and labels.unique().numel()==40
labels=labels[:,0]
def assay(k,w):
    log=[];exact=[]
    for bypass in (-1,7,12):
        v,q,h=scores(w,lang,bypass)
        log.append(v.reshape(-1,3))
        if bypass<0:exact=q.view(-1,3)
    lp=t.stack(log,-1)
    tr=lp[:308].view(77,2,2,3,3)
    gr=exact[:308].view(77,2,2,3)
    gap=tr[:,:,:,0]-tr[:,:,:,1]
    spec=gap[:,:,0]-gap[:,:,1]
    v=lp[308:].view(48,2,3,3,3)
    ex=v[:,0,:,0]-v[:,0,:,1];reg=v[:,1,:,0]-v[:,1,:,1]
    c=ex[:,0]-ex[:,2]
    verbs=[];languages=[]
    for j in (0,1):
        sl=slice(13+j*32,45+j*32)
        languages.append(dict(translation=gr[sl,:,0,0].float().mean(0),copy=gr[sl,:,0,1].float().mean(0),
            gap=ci(gap[sl,:,0,0],2.05),foil=ci(tr[sl,:,0,0,0]-tr[sl,:,0,2,0],2.05),cost=ci(spec[sl,:,:1]-spec[sl,:,1:],2.05)))
        sl=slice(8+j*20,28+j*20)
        verbs.append(dict(regular=ci(reg[sl,0,0]-reg[sl,1,0],2.1),errors=(ex[sl,0,0]<0).sum(),exception=ci(ex[sl,0,0],2.1),cost=ci(c[sl,:1]-c[sl,1:],2.1)))
    y=logits(w,last(w,cue,n)).log_softmax(-1)
    z=y[:,labels].exp().view(40,3,2,40)
    top=y.argmax(-1).view(40,3,2)
    hit=top==labels[:,None,None];valid=t.isin(top,labels)
    mass=z.sum(-1);correct=z[A(40),:,:,A(40)]
    a=t.stack([hit,valid&~hit,valid,mass,correct,1-correct/mass.clamp_min(1e-30)],3)
    return dict(translation=languages,past=verbs,facts=ci(a.mean(2),2.03),rows=a[:,:,:,[0,2,5]],error_rows=ex[:,0,0]<0)
run(assay)
