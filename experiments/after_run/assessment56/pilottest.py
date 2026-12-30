"""Independent saved-weight audit. Only the 16 endpoints of the original eight intervals."""
from denseobs import Probe
from lastpos import *
p=Probe();archive=src('pilot')
def assess(k,w):
    key,where,offset=next((key,name,k-r[name]) for key,r in p.cases.items() for name in ('event','quiet') if k-r[name] in [0,20])
    row=p.cases[key];f=row['family']
    diff=[]
    for j,family in enumerate([f,4-f]):
        x,tgt,foil=p.panels[family]
        L=Cache(w,x,t.full((len(x),),x.size(1),device=gpu,dtype=t.long))
        assert len(x)==1024
        i,u=divmod(row['unit'],1536)
        def score(h):
            output=logits(w,h).double().log_softmax(1)
            a=output[A(len(x)),tgt.repeat(2)]
            if foil is not None:a=a-output[A(len(x)),foil.repeat(2)]
            b,c=a.chunk(2)
            return (b-c)*(p.orient if foil is None else 1)
        b=score(L.h)
        units=I(src('calibration')['states'][str(key)]['units'])
        assert units[0]==u and (units<1536).all() and mask[i,units].all()
        units=units+1536*i  # Probe stores local indices, Cache.knock expects global addresses.
        assert units[0]==row["unit"] and units.unique().numel()==3
        d,m,r=[b-score(L.knock(L.ix,unit.view(1),start=i)) for unit in units]
        v=L.z[:,i,u].double()
        contrast=(v[:512]-v[512:])*row['polarity']
        y=t.stack([b,contrast,d,m,r,d-m,d-r],1).view(2,256,7)
        a=ci(y.transpose(0,1),4)
        ref=T(archive[str(key)][where]['level'][offset][j])[:,:7].double()
        diff.append((a-ref).abs().amax((0,2)))
    err=t.stack(diff)
    log("comparison",k,err.tolist())
    assert err.max()<.0005
    return dict(maximum=err.max(),errors=err)
run(assess)
