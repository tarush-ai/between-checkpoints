"""Blind view: N,D signs, two read-only writers, no interior vectors."""
from common11 import *
import base64,zlib
def receipt(k):
    r=h.doc("receipt"+k)
    if 'summary' in r:
        b=zlib.decompress(base64.b64decode(r['summary']));assert h.sha(b)==r['sha']
        return json.loads(b)
    return r
def pin(a):
    return h.sha(a.detach().contiguous().cpu().numpy().tobytes())
def frame():
    rows=json.loads((SITE.parent/'reference-frame.json').read_bytes())['addresses']
    ids=T([r['ids'] for r in rows],I)
    assert (ids//1536==ar(16)[:,None]).all()
    u=ids%1536
    assert u.shape==(16,96) and (u>=0).all() and (u<1536).all()
    assert (T([r['layer'] for r in rows],I)==ar(16)).all()
    assert visible().gather(1,u).all() and (u.sort(1).values.diff(dim=1)>0).all()
    # Decode flattened coordinates separately, including layer/site transposition canaries.
    j=(u+ar(16)[:,None]*1536).flatten()
    can=ar(2*16*1536).reshape(2,16,1536)
    def masked(row):
        return row.flatten(1)[:,j]
    assert t.equal(can.gather(2,u.expand(2,-1,-1)).flatten(1),masked(can))
    assert t.equal(j%1536,u.flatten()) and t.equal(j//1536,ar(16).repeat_interleave(96))
    return u
def rows(k,u):
    z=obs(k)
    def read(s):
        x=z(s)[:64].reshape(64,16,1536)
        a=x.gather(2,u.expand(64,-1,-1)).flatten(1)
        assert t.equal(a,x.flatten(1)[:,(u+ar(16)[:,None]*1536).flatten()])
        return a
    return t.cat((read("N"),read("D")))
def writers(w,u):
    return t.cat([w[f"blocks.{l}.ff_out.weight"].T[u[l]] for l in range(16)]).double()
def lab(s,q):return ((s>q).int()-(s< -q).int()).to(t.int8)
def surface(a,v):
    u,w=v[0],v[-1]
    p,q=a[0],a[-1]
    x=(u*u).sum(-1);y=(w*w).sum(-1);z=(u*w).sum(-1)
    return q*q*y+p*p*x-2*p*q*z,q*(y-z)-p*(z-x)
def predict(a,v,k):
    n,d=surface(a,v)
    out={}
    b=(a[1:]+a[:-1])/2
    def add(name,mean):
        out[name]=lab(n-2*d*mean,.1*n+1e-10)
    add('end',(a[0]+a[-1])/2)
    add('mean',b.mean(0))
    for times in [[10],[7,13],[4,8,12,16]]:
        m=len(times)
        for tag,q in [('fixed',T(times,I)),('random',at(19,270002+k+m)[:m].sort().values+1)]:
            j=t.cat((T([0],I),q,T([20],I)))
            add(tag+str(m),((a[j[1:]]+a[j[:-1]])*j.diff()[:,None,None]).sum(0)/40)
    return out
def seal(a,v,p):
    return dict(a=pin(a),v=pin(v),labels=pin(t.stack(list(p.values()))))
def run(item):
    u=frame()
    out={}
    for k in item['windows']:
        s=tick()
        v=t.stack([writers(weights(i),u) for i in (k,k+20)])
        a=t.stack([rows(i,u) for i in range(k,k+21)]).double()
        assert a.isfinite().all() and v.isfinite().all()
        r=tick()
        p=predict(a,v,k)
        z=tick()
        out[k]=dict(seal=seal(a,v,p),read=r-s,forecast=z-r,
                    calls={n:(q*p['end']<0).reshape(2,-1).sum(1) for n,q in p.items()})
        print('FORECAST',k,out[k]['seal'],flush=True)
    return dict(rows=out)
