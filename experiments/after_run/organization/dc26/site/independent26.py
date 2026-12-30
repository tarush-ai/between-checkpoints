"""Second implementation of anchor loss measurement. Explicit complete prefixes and all held directions."""
from action26 import *
from readback26 import receipt
def explicit(w,x,l,d):
    def replace(j,which,z):
        if which=='write' and j==l:
            delta=t.zeros_like(z)
            delta[:,-1]=d
            return z+delta
        return z
    z,marks=passnet(w,x,replace,False,True)
    return z[:,-1]
def measure(w,p,l):
    ids=ar(2304).view(3,768)[:,512:].flatten()
    x=p['x'][ids];options=p['menu'][ids]
    y=p['y'][ids]
    gold=options[ar(len(x)),y];foil=options[ar(len(x)),1-y]
    assert t.equal(gold,p['alt'].roll(-768)[ids])
    spare=p['alt'][ids]
    rows=[];errors=[]
    W=w['ff_out.weight']
    for ii in ar(len(x)).split(128):
        i=ids[ii];q=t.cat([x[ii],p['spare'][i]])
        c=End(w,q)
        base=explicit(w,q,l,t.zeros_like(c.end))
        raw=(base@W.T).double()
        clean=raw.log_softmax(1)
        err=(raw-(c.clean@W.T)).abs().amax()
        changes=[]
        for pick in [gold,foil]:
            u=W[pick[ii]]*w['ln_f.weight']
            u=u/u.norm(dim=-1,keepdim=True)*1.28
            delta=t.cat([u,u])
            z=explicit(w,q,l,delta)
            z0=c.suffix(l,hidden(c,l)+delta)
            a=(z@W.T).double()
            s=a.log_softmax(-1);s0=(z0@W.T).double().log_softmax(-1)
            errors.append(t.stack([err,(a-z0@W.T).abs().amax(),(s-s0).abs().amax(),(clean-(c.clean@W.T).double().log_softmax(-1)).abs().amax()]))
            change=s-clean
            g,sp=change.chunk(2);ix=ar(len(ii))
            gain=g[ix,gold[ii]];margin=gain-g[ix,foil[ii]];harm=-sp[ix,spare[ii]]
            tv=(s[:len(ii)].exp()-clean[:len(ii)].exp()).abs().sum(1)/2
            changes.extend([gain,margin,harm,tv])
        ix=ar(len(ii))
        cl=clean[ix,gold[ii]]
        rows.append(t.stack([*changes,cl-clean[ix,foil[ii]],cl],1))
        del c
    return t.cat(rows).view(3,256,10).mean(1),t.stack(errors).amax(0)
def run(item):
    p=prompts(prior('bank'),[1,2,3])
    ref={}
    for k in item['refs']:
        if k.startswith('w'):
            for w in receipt(k)['windows']:
                for r in w['rows']:
                    if r['day'] in item['models']:
                        ref[r['day'],r['l']]=T(r['oracle'])[:,[0,1,2,3,4,5,6,7,10,11]]
    checks=[]
    for k in item['models']:
        w=physical(k)
        for l in hooks:
            vals,err=measure(w,p,l)
            diff=(vals-ref[k,l]).abs().amax(0)
            checks.append(dict(day=k,l=l,parity=err,delta=diff))
        del w
        print('anchor check',k,flush=True)
    assert len(ref)==len(checks)
    return dict(checks=checks,parity=t.stack([x['parity'] for x in checks]).amax(0),
        delta=t.stack([x['delta'] for x in checks]).amax(0),n=len(checks))
