"""Q099x. Artificial associations in first moments only. Scratch parents and all-aligned counterfactuals."""
from engine31 import *
def model(tr):return {n.removeprefix("transformer."):p.detach() for n,p in tr.model.named_parameters()}
def effect(tr,inputs):
    w=model(tr)
    return t.cat([End(w,x).clean for x in inputs.split(256)]).double().reshape(512,2,-1,384)
def diagnose(measures,seed):
    # Margins have already been signed within each paired assignment.
    primary=measures[:,:,0]
    spare=measures[:,:,1]
    p,r,s=primary[2:5]
    values=t.stack([(p-r)*.5,p-s,p-primary[0],primary[0]-r,(spare[2]-spare[3])*.5,spare[2]-spare[4]])
    avg=values.mean(1)
    sd=values.std(1)
    radius=3.5*sd/T(512).sqrt()
    eligible=((avg[:4]-radius[:4]>.02).all()&((avg[4:].abs()+radius[4:])<.02).all())
    n=30000
    g=gen(seed)
    noise=t.randn((n,len(sd)),device=D,dtype=F,generator=g)*sd/T(512).sqrt()
    accepted=(noise[:,:4]+.1-radius[:4]>.02).all(1)&(noise[:,4:].abs()+radius[4:]<.02).all(1)
    adverse=(noise.abs()>radius).any(1)
    power=accepted.double().mean();false=adverse.double().mean()
    eps=(T(4/.01).log()/(2*n)).sqrt()
    return dict(effects=avg,bound=radius,signal=eligible,law=[power,false,eps],pass_gate=eligible&(power-eps>=.8)&(false+eps<=.05))
