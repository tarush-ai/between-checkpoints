"""Independent 21-visit verification with explicit attention and symmetric finite differences."""
from action26 import *
from readback26 import receipt
def sweep(states,bank,cfg):
    p=prompts(bank,[1,2,3]);y=p['y'];n=len(y)
    src=receipt('reference')['windows'][0]
    assert list(states)==list(range(src['start'],src['start']+21))
    opts=p['menu'];ans=opts[ar(n),y];op=opts[ar(n),1-y]
    held=ar(n).view(3,768)[:,512:].flatten()
    cal=ar(n).view(3,768)[:,256:512].flatten()
    ix=t.cat([cal,held])
    check=[];changes=[];schedule=[]
    for j,(day,w) in enumerate(states.items()):
        W=w['ff_out.weight']
        lines=[];gates=[]
        for l in hooks:
            sr=src['rows'][j*2+hooks.index(l)]
            assert (sr['l'],sr['day'])==(l,day)
            tests=[];true=[]
            for sl in ix.split(192):
                x=p['x'][sl]
                model=End(w,x)
                def raw(z,idx):
                    return (z@W.T).double().log_softmax(-1).gather(-1,idx.expand(*z.shape[:-1],idx.size(-1)))
                # Reconstruct from final queries of full-prefix paths.
                def path(q,arm=None):
                    def edit(i,kind,value):
                        if i==l and kind=='write' and arm is not None:
                            value=value.clone();value[:,-1]+=arm
                        return value
                    z,_=passnet(w,q,edit,False,True)
                    return z[:,-1]
                ids=t.stack([ans[sl],op[sl]],1)
                alt=p['alt'][sl,None]
                base=raw(path(x),ids)
                spare=raw(path(p['spare'][sl]),alt)
                delta=nn.normalize(w['ln_f.weight']*W[opts[sl]],dim=2)*1.28
                direct=t.stack([raw(path(x,q),ids)-base for q in delta.transpose(0,1)])
                sh=t.stack([spare-raw(path(p['spare'][sl],q),alt) for q in delta.transpose(0,1)])
                gain=direct[...,0].T;gap=(direct[...,0]-direct[...,1]).T
                damage=sh[...,0].T
                # Central difference approximates the true local derivative without backward.
                v=model.before[l+1]
                pulse=delta.transpose(0,1)/16
                side=model.suffix(l,v+t.cat([pulse,-pulse]))
                high,low=raw(side,ids)[...,0].chunk(2)
                zero=(high-low).T*8
                i=ar(len(sl));tgt=y[sl]
                good=(gain[i,tgt]>.001)&(gap[i,tgt]>.02)&(damage[i,tgt]<=.0005)
                tests.append(t.stack([base[:,0]-base[:,1],good.double()],1))
                true.append(t.stack([gain,zero,damage,gap],-1))
                del model
            test=t.cat(tests).reshape(2,3,256,2)
            ids0=y[cal].view(3,256)
            cc=[]
            for i in [0,1]:
                adv=test[0,:,:,0][ids0==i].view(3,128)
                cc.append(((adv>0).sum(1)>=96)&(adv.mean(1)>.02)&((test[0,:,:,1]>0)&(ids0==i)).any(1))
            supported=cc[0]&cc[1]
            z=t.cat(true)[768:].view(3,256,2,4)
            gold=z[ar(3)[:,None],ar(256),y[held].view(3,256)]
            check.append(dict(day=day,l=l,eligibility=supported,old=sr['eligible'],mean=gold.mean(1),
                drift=(gold.mean(1)[:,[0,2,3]]-T(sr['oracle'])[:,[0,2,1]]).abs().max()))
            lines.append(z);gates.append(supported)
        changes.append(t.stack(lines));schedule.append(t.stack(gates))
        print('verified state',day,flush=True)
    x=t.stack(changes)
    gate=t.stack(schedule)
    gain=x[...,0];d=x[...,1]
    valid=(gate[1:]&gate[:-1])[:,:,:,None,None]
    def events(v):return valid&(((v[:-1]>.001)&(v[1:]<-.001))|((v[1:]>.001)&(v[:-1]<-.001)))
    ref=events(gain)
    concord=events(d)&ref&((gain[1:]*d[1:])>0)
    robust=concord&events(gain*.8)&events(d*.8)
    def count(z):return z.sum((0,3,4))
    return dict(check=check,physical=count(ref),concord=count(concord),robust=count(robust),dates=robust.sum((-2,-1)),
        max_delta=t.stack([r['drift'] for r in check]).max(),gateChanges=(gate!=T([r['old'] for r in check],t.bool).reshape_as(gate)).sum())
