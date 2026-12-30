"""Final double-reversal reduction for the eight P3 transition packets."""
def twice(p):
    # Order of signs is current gradient, actual parameters, full environment.
    # All three quantities must exceed one shared per-block floor.
    state=p['changes'].double()
    swaps=p['swaps'].double()
    assert t.equal(p['address'].long(),ids)
    loc=state[...,0]
    cur=state[...,2]
    env=swaps[...,3]
    x,g,last,_=swaps.unbind(-1)
    interaction=last-loc
    errs=5*state[...,7]
    def summarize(j,mult):
        z=loc[j]
        floor0=t.maximum(.01*mult*rms0(z),errs[j])
        ok=(t.minimum(t.minimum(z.abs(),cur[j].abs()),env[j].abs())>floor0)&p['support'][j,None]
        a=(cur[j]*z<0)
        b=(env[j]*z<0)
        cells=t.stack([((2*a.long()+b.long()==i)&ok).sum(0) for i in range(4)]+[(~ok).sum(0)],1)
        n=ok.sum(0)
        expected=div(((a&ok).sum(0)*(b&ok).sum(0)).double(),n)
        mass=t.stack([(env[j].abs()*(ok&(2*a.long()+b.long()==i))).sum(0) for i in range(4)],1)
        # What single cumulative addition is sufficient and what survives removing it?
        y=ok&b
        def opposite(v):return (v*z<0)&(v.abs()>floor0)
        flip=opposite(z+x[j])
        keep=opposite(env[j]-x[j])
        interactionFlip=opposite(last[j])
        inherit=t.stack([y.sum(0),(y&flip).sum(0),(y&keep).sum(0),(y&flip&~keep).sum(0),
            (y&interactionFlip).sum(0),(y&(x[j].abs()>z.abs()+g[j].abs()+interaction[j].abs())).sum(0)],1)
        return cells,expected,mass,inherit,t.where(ok,2*a.long()+b.long(),4)
    layers=[summarize((ids//1536)==b,1.) for b in range(16)]
    cc,ex,ms,ih,flag=map(list,zip(*layers))
    c=t.stack(cc)
    labels=t.cat(flag)
    assert t.equal(c.sum(0).sum(1),T([23521,23521],I))
    winner=env[:,0].abs().masked_fill(labels[:,0]!=3,-1).argmax()
    example=t.stack([ids[winner].double(),cur[winner,0],loc[winner,0],env[winner,0],x[winner,0],
                     g[winner,0],interaction[winner,0],labels[winner,0].double()])
    sensitivity=t.stack([t.stack([summarize(ids//1536==b,m)[0] for b in range(16)]).sum(0) for m in [.5,2.]])
    return dict(counts=c.sum(0),layer=c,expected=t.stack(ex).nansum(0),mass=t.stack(ms).sum(0),
        inherit=t.stack(ih).sum(0),example=example,sensitivity=sensitivity),labels

