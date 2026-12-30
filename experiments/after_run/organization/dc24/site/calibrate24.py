import torch as t
from metrics18 import T
from select23 import load
def controls(docs):
    pairs=[];u=[];ds=[]
    for arm,dates in [('U',[3840,5760,10080,14640,22080,26880]),('D',[3840,26880])]:
        for k in dates:
            group=[d for d in docs if d['item']['tag']=='AA' and d['item']['arm']==arm and d['item']['parent']==k]
            a,b=sorted(group,key=lambda r:r['item']['twin'])
            assert a['parent']==b['parent'] and a['bank']==b['bank']
            left,right=T([a['rows'],b['rows']])
            loss=(right[:,4]-left[:,4]).mean()
            abs_ms=(T(b['wall_s'])-a['wall_s'])*1000/3
            if arm=='U':u.extend([left,right])
            else:
                assert a['endpoint']==b['endpoint'] and a['proof']==b['proof']
                ds.append(abs_ms)
            pairs.append(dict(arm=arm,parent=k,loss=float(loss),delta_ms=float(abs_ms),identical=a['endpoint']==b['endpoint'],
                largest_abs_step=(left[:,[4,9,10,11]]-right[:,[4,9,10,11]]).abs().amax(0).tolist()))
    z=t.stack(u).view(6,2,4,-1)
    mu=z[:,:,:,4].mean(-1)
    spacing=t.pow(T(2.),mu.abs().amax().log2().floor()-23)
    dif=(mu[:,0]-mu[:,1]).abs().max()
    return dict(aa=pairs,unit=float(spacing),observed=float(dif),tolerance=float(t.maximum(dif,spacing)),
        floor_ms=float(t.stack(ds).abs().max()),n=6,rule='abs paired mean U-local, TOST 90% central, t(5) 2.015048373')
def run(item,grant):
    docs=load(grant)
    assert len(docs)==16
    return controls(list(docs.values()))
