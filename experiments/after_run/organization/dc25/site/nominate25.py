from action25 import *
def run(item):
    b=prior('panels')
    frames=[weights(k) for k in dates]
    out={};rosters={};priv={};positive=visible().flatten()
    for j in tasks:
        p=panel(b,j,['C0']);x=p['x']
        c=End(frames[-1],x)
        q=t.stack(c.prod,1)
        diff=q[:256]-q[256:]
        score=diff.mean(0).abs()/(diff.std(0)+1e-8)
        winners=score.masked_fill(~visible(),-t.inf).argmax(1)+1536*ar(16)
        rows=t.cat([winners,T([historic[j]],I)])
        assert positive[rows].all()
        del c
        rosters[j],residual=controls(End(frames[0],x),rows,253001+j*100)
        priv[j]=dict(trios=rosters[j],residual=residual)
    selection=[combine(w,b,['C0'],rosters) for w in frames[1:]]
    for j in tasks:
        x=selection[1][j][:,:,:10]
        shift=x-selection[0][j][:,:,:10]
        base=x[0,:,7].mean().abs()
        delta=next((a for a in [.005,.01,.02] if .001*base<=a),.02)
        ids=[int(vote(v[:16]).argmax()) for v in (x,shift)]
        signs=t.stack([v[i,:,:2].mean(0).sign() for i,v in zip(ids,(x,shift))])
        priv[j].update(change=shift.clone(),choices=ids,signs=signs,delta=delta)
        out[j]=dict(rows=rosters[j],logmatch=priv[j]['residual'],endpoint=ids[0],paired=ids[1],signs=signs,scale=base,
                    delta=delta,clean=competence(x[0:1],j),votes=t.stack([vote(v) for v in (x,shift)]))
    return dict(arms=out),priv
