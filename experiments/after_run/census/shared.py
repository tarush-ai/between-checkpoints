from collections import deque
wire=doc('wire')
vis=ok.nonzero().flatten().tolist()
visible=set(vis)
assert all(('obs'+str(k) in inputs)==(k in visible) for k in range(N)) if req['mode'] in ('pilot','audit','graph','census','replicate','geometry','binding','communities','native','balanceIndex','gridAudit','transfer') else True
U=24576
mask=eligible.flatten()
ids=ar(U)[mask]
w=T(doc('examples')['weights'])
assert w.shape==(64,) and (w>0).all() and abs(w.sum()-1)<1e-12
r=ar(32)
gold=((r>>2)&1)^(r&1)^((r>>3)&(r>>1)&1)
gs=1.-2*gold.double()
def fetch(k):
    f,p=inputs['obs'+str(k)]
    buf=bytearray(p['size'])
    assert os.preadv(f,[buf],0)==len(buf) and sha(buf)==p['sha256']
    return buf
def stream(times):
    with ThreadPoolExecutor(max_workers=5) as pool:
        q=deque(pool.submit(fetch,k) for k in times[:10])
        for i,k in enumerate(times):
            buf=q.popleft().result()
            if i+10<len(times):q.append(pool.submit(fetch,times[i+10]))
            yield k,buf
def decode(k,buf):
    fields=wire['update' if k else 'zero']
    gpu=t.frombuffer(buf,dtype=t.uint8).cuda()
    def get(field):
        b=fields[field]
        v=gpu.narrow(0,b['offset'],b['bytes'])
        if field=='M':return v.view(*b['shape']).bool()
        assert b['dtype']=='f32'
        return v.view(t.float32).reshape(*b['shape'])
    def product(n):
        return get(n).reshape(-1,U)[:,ids].double()
    n=product('N')
    l=product('D')[:64]
    b=product('D')[64:96]
    c=product('C')
    key=product('key')
    ev=product('evidence')
    assert [len(x) for x in (n,l,b,c,key,ev)]==[64,64,32,32,32,16]
    return get,(n,l,b,c,key,ev)
def tasks(p):
    n,l,b,c,key,ev=p
    return [*(l[0::2]-l[1::2]).reshape(4,8,-1).unbind(),c[:16]-c[16:],(b*gs[:,None]).reshape(8,4,-1).mean(1)]
def contrasts(ts):
    h=t.stack([t.stack([v[0::2].mean(0),v[1::2].mean(0)]) for v in ts])
    a=t.stack([t.stack([(v[0::2]*h[i,0]>0).sum(0),(v[1::2]*h[i,1]>0).sum(0)]) for i,v in enumerate(ts)])
    valid=(h[:,0]*h[:,1]>0)&(a.amin(1)>=T([2,2,2,2,4,2])[:,None])
    return h,valid
def hot(i):
    v=arr('hot'+str(i)).reshape(32,U,-1)
    return v[:,ids,:].masked_fill(~ok[i*128:i*128+v.size(-1)],t.nan)
def normed(x):
    y=x-x.mean(0)
    norm=y.norm(dim=0)
    return y/norm.clamp_min(1e-30),norm
def neighbors(x,query):
    y,n=normed(x)
    scores=y[:,query].T@y
    allow=(n[query,None]>1e-12)&(n>1e-12)&(query[:,None]!=ar(len(ids)))
    same=ids[query,None]//1536==ids//1536
    vals=[];peers=[]
    for group in (same,~same):
        for sign in (1,-1):
            v,j=(scores*sign).masked_fill(~(allow&group),-t.inf).topk(9)
            vals.append(v);peers.append(j)
    return t.stack(vals),t.stack(peers)
def queries():
    return t.cat([t.where(ids//1536==i)[0][rand((int(eligible[i].sum()),)).argsort()[:16]] for i in range(16)])
def source_check(k,get,p,h):
    n,l,b,c,key,ev=p
    d=tasks(p)
    x=t.stack([w@n,w@n.square(),w@(n>0).double(),t.stack(d[:4]).mean((0,1)),d[4].mean(0),d[5].mean(0)])
    y=h[[8,9,10,13,14,15]].double()
    assert t.isfinite(x).all() and t.allclose(x,y,atol=2e-7,rtol=2e-7),("panel",k,(x-y).abs().amax(1).tolist())
    if k and k-1 in visible:
        m=get('M');cnt=m.sum(1)
        e=get('E').reshape(96,U)[:,ids].double()
        f=get('F').reshape(96,U)[:,ids].double()
        assert (get('CE')[~m[:,:-1]]==0).all() and not m[:,-1].any()
        assert (e[cnt==0]==0).all() and f[cnt>0].isfinite().all()
        y2=t.stack([e.abs().sum(0),cnt.double()@f.nan_to_num()/cnt.sum()])
        assert t.allclose(y2,h[[24,27]].double(),atol=2e-7,rtol=2e-7)
        assert t.equal(get('theta')[2].flatten()[ids],h[19])
    return (x-y).abs().amax(1)
def tile_write(name,v):
    put('tile-'+str(name),v.contiguous().cpu().numpy().tobytes())
def tile_read(name):
    return arr('tile-'+str(name)).reshape(-1,23,len(ids))
def splitfit(a,b):
    # Two-fold normalized-weight prediction, with near-constant regressors censored.
    errs=[]
    for i in (0,1):
        p=w[i::2];p=p/p.sum()
        u=a[i::2];v=b[i::2]
        mu=p@u;mv=p@v
        d=u-mu
        var=p@d.square()
        beta=div(p@(d*(v-mv)),var)
        use=var>1e-20+1e-12*(p@u.square())
        x=a[1-i::2];y=b[1-i::2]
        q=w[1-i::2];q=q/q.sum()
        err=q@(y-mv-beta*(x-mu)).square()
        base=q@(y-x).square()
        shift=q@(y-x+mu-mv).square()
        errs.append(t.stack([base,shift,err,beta]).masked_fill(~use,t.nan))
    out=t.stack(errs)
    return out.mean(0),out[:,3].amax(0)<0
def writeenergy(a,b,n,m,d):
    # Contrast projections. Error in squares bounded using original relative norm envelope.
    delta=b-a
    z=delta*(b*m.square()-a*n.square())+a*b*d.square()
    v=a.square()*n.square()+b.square()*m.square()-a*b*(n.square()+m.square()-d.square())
    err=4.000001e-7*(delta.abs()*(b.abs()*m.square()+a.abs()*n.square())+(a*b).abs()*d.square())
    err+=1e-13*((b.square()+(a*b).abs())*m.square()+(a.square()+(a*b).abs())*n.square())+1e-35
    return z,err,(z-v).abs()
