"""Second derivation. Integrate a dot (delta v) against net vector, one layer at a time."""
from common11 import *
def verify(A,V,seed):
    counts=[];errors=[];precision=[]
    for v,a in zip(V.double().split(96,1),A.double().split(96,2)):
        ab=a[[0,-1]];vb=v[[0,-1]]
        net=ab[1,:,:,None]*vb[1]-ab[0,:,:,None]*vb[0]
        size=net.square().sum(2)
        limit=.1*size+1e-10
        area=(a[1:]+a[:-1])/2
        # Direct target defined from trapezoidal writer velocity.
        hard=size-2*(net*(v.diff(dim=0)[:,None]*area[:,:,:,None]).sum(0)).sum(2)
        lab=lambda z:z.sign()*(z.abs()>limit)
        label=lab(hard)
        g=t.einsum('bjd,tjd->tbj',vb,v)
        h=ar(21).double()[:,None,None]/20
        linear=g[:1]+h*(g[-1:]-g[:1])
        def score(b):
            projected=b[:,1,None]*ab[1]-b[:,0,None]*ab[0]
            return size-(projected.diff(dim=0)*(2*area)).sum(0)
        # Recompute using FP64 endpoints. Quantize only the intended operands.
        inside=g.clone();inside[1:-1]=inside[1:-1].float().double()
        outer=g.clone();outer[[0,-1]]=outer[[0,-1]].float().double()
        # Algebraically defensible bound for a rounded interior dot from the original FP32 word.
        ulp=(t.nextafter(inside[1:-1].float().abs(),t.full_like(inside[1:-1].float(),t.inf)).double()-inside[1:-1].abs())
        rad0=((a[2:]-a[:-2]).abs()*(ab[1].abs()*ulp[:,1,None]+ab[0].abs()*ulp[:,0,None])).sum(0)*.500001+1e-10
        vals=[]
        for y in [g,inside,outer,g.float().double()]:
            sc=score(y);wrong=label!=lab(sc)
            vals.append(t.stack([wrong.sum(),(label*lab(sc)<0).sum(),(sc-hard).abs().max(),(wrong&((sc.abs()-limit).abs()>rad0)).sum()]))
        precision.append(t.stack(vals))
        q=g-linear
        dc=(q[1:-1,0]+q[1:-1,1])/2
        ac=(q[1:-1,1]-q[1:-1,0])/2
        peak=t.stack([dc.abs().amax(0),ac.abs().amax(0)])
        scale=t.nextafter(peak.float(),t.full_like(peak.float(),t.inf)).clamp_min(1e-40)
        def compress(bits):
            step=scale.double()/(2**(bits-1)-1)
            # Physically round-trip the code words, including its binary32 scales.
            typ=t.int8 if bits<=8 else t.int16
            data=(t.stack([dc,ac],1)/step).round().to(typ)
            assert not (data.double().abs()>=2**(bits-1)).any()
            wire=t.cat([scale.reshape(-1).view(t.uint8),data.reshape(-1).view(t.uint8)])
            amp=wire[:scale.numel()*4].view(t.float32).reshape_as(scale).double()/(2**(bits-1)-1)
            values=wire[scale.numel()*4:].view(typ).reshape_as(data).double()*amp
            y=linear.clone()
            y[1:-1]+=t.stack([values[:,0]-values[:,1],values[:,0]+values[:,1]],1)
            est=score(y)
            rad=(a[2:]-a[:-2]).abs().sum(0)*((ab[1]-ab[0]).abs()*amp[0]+(ab[1]+ab[0]).abs()*amp[1])*.50000001+1e-10
            assert ((hard-est).abs()<=rad).all()
            uncertain=((est.abs()-limit).abs()<=rad)
            wrong=lab(est)!=label
            assert not (wrong&~uncertain).any()
            return t.stack([wrong.sum(),uncertain.sum(),uncertain.any(0).sum(),(wrong&(lab(est)*label<0)).sum(),
                  (lab(score(g.float().double()))!=label).sum(),T(wire.numel())])
        counts.append(t.stack([compress(b) for b in (4,8,16)]))
        errors.append((hard-score(g)).abs().max())
    return dict(precision=t.stack(precision),direct=t.stack(errors).max(),checks=t.stack(counts).sum(0))
