from lab28 import *
def bank(x):
    v=x[:,:1];same=v.expand(-1,9).clone()
    diverse=t.cat([x[:,1:9],v],1)
    # Contrasting token anywhere and EOS, plus a matched multiset moved to the left.
    other=(v+71)%48000+32
    assert (other!=v).all()
    e=same.clone();e[:,7]=50279
    near=same.clone();near[:,7]=other[:,0]
    far=same.clone();far[:,0]=other[:,0]
    mix=diverse.clone();mix[:,7]=v[:,0]
    return t.cat([same,near,far,e,diverse,mix])
def measure(w,x,picks=None):
    n=len(x);layers0=[3,5,15]
    _,a=passnet(w,bank(x),grad=False,explicit=True)
    out=[]
    for j,l in enumerate(layers0):
        u=allowed(l)
        act=a[l][2].view(6,n,9,1536)
        if picks is None:
            dev=(act[0,:,0]-act[4,:,-1]).mean(0)
            winner=u[dev[u].abs().argmax()]
            out.append(t.stack([winner.double(),dev[winner].double()]))
        else:
            idx=picks[j,0].long()
            valid(l,idx[None])
            p=act[:,:,:,idx].double()
            y=t.cat([p[:1,:,0],p[:1,:,1],p[:1,:,3],p[:,:,-1]],0)
            # first, run2, run4, run9, immediate, distant, EOS, diverse, mixed last duplicate
            ref=picks[j,1]
            gap=ref.abs()/2
            vals=y*ref.sign()
            g=vals[[0,3,3]]-vals[[7,7,4]]
            out.append(dict(l=l,u=idx,mean=y.mean(1),threshold=gap,n=n,passes=(g.mean(1)>gap).all(),
                 contrasts=g.mean(1),held=(g>gap).all(0).sum(),drift=(y[0]-y[3]).abs().max()))
    return out
def run(item):
    x=natural()
    picks=t.stack(measure(physical(29052),x[:128]))
    rows=[]
    for k in item['models']:
        w=physical(k)
        for s,v in enumerate(x[128:].chunk(2)):
            rows.extend([dict(r,k=k,split=s+1) for r in measure(w,v,picks)])
    return dict(rows=rows,selection=picks)
