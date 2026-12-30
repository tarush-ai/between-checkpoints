from ops import *
import ast
T=lambda x:t.as_tensor(x,device=gpu)
I=lambda x:t.as_tensor(x,device=gpu,dtype=t.long)
A=lambda n:t.arange(n,device=gpu)
def arr(name):
    f=Path('in_'+name).read_bytes()
    assert f[:6]==b'\x93NUMPY'
    i=10 if f[6]==1 else 12
    n=int.from_bytes(f[8:i],'little')
    h=ast.literal_eval(f[i:i+n].decode())
    assert not h['fortran_order']
    dtype={'<i4':t.int32,'<i8':t.int64,'<u2':t.int16,'<f4':t.float32,'<f8':t.float64,'|b1':t.bool}[h['descr']]
    z=t.frombuffer(bytearray(f[i+n:]),dtype=dtype).cuda().view(h['shape'])
    return z.long()&65535 if h['descr']=='<u2' else z
def src(n):return json.loads(Path('in_'+n).read_bytes())
def getw(k):
    if k:return weights(k)[0]
    doc=json.loads(checked('0/state')[0])
    f,_,_=M['inputs']['0/snapshot']
    n,h=doc['pins']['model.pt']
    assert doc['order'][0]=='model.pt'
    blob=os.pread(f,n,0)
    assert hashlib.sha256(blob).hexdigest()==h
    w=t.load(io.BytesIO(blob),map_location=gpu,weights_only=True)
    assert len(w)==99
    return {k.removeprefix('model.').removeprefix('transformer.'):z for k,z in w.items()}
def ci(x,z=1.98):
    x=x.double()
    a=x.mean(0); r=z*x.std(0)/len(x)**.5
    return t.stack([a,a-r,a+r],-1)
def packout(z):
    if t.is_tensor(z):
        assert t.isfinite(z).all()
        return z.tolist()
    if isinstance(z,dict):return {str(k):packout(v) for k,v in z.items()}
    if isinstance(z,(list,tuple)):return [packout(v) for v in z]
    return z
def run(fn,label=None,dates=None):
    out={};start=clock()
    if dates is None:dates=M['model_dates']
    for k in dates:
        a=clock()
        w=getw(k)
        assert len(w)==99 and w['ff_out.weight'].shape==(50304,384)
        result=fn(k,w)
        out[k]=packout(result)
        del w,result
        log(M['mode'],k,round(clock()-a,3))
    save(**{(label or M['mode'])+'.json':dict(states=out,wall=clock()-start,peak=t.cuda.max_memory_allocated())})
mask=t.zeros((16,1536),dtype=t.bool,device=gpu)
for i,r in enumerate(M['allowed']):mask[i,I(r)]=True
assert mask.sum()==23521
def lists(seed,n):
    g=t.Generator(device=gpu).manual_seed(seed)
    z=t.rand(n,50252,device=gpu,generator=g).topk(38,dim=1).indices+2
    x=t.cat([t.full_like(z[:,:1],50279),z[:,:24],z[:,:12]],1)
    y=x.clone();y[:,-12:]=z[:,24:36]
    return x,y,z[:,12],z[:,36]
def logprob(w,h,targets):
    return -F.cross_entropy(F.linear(oracle.rms(h)*w['ln_f.weight'],w['ff_out.weight']).flatten(0,-2),targets.reshape(-1),reduction='none').view_as(targets)
def W(w,i,n):return w[f'blocks.{i}.{n}.weight']
def ffn(w,i,h):
    u,g=F.linear(oracle.rms(h)*W(w,i,'ff_norm'),W(w,i,'ff_proj')).chunk(2,-1)
    return h+F.linear(u*F.silu(g),W(w,i,'ff_out'))

def js(a,b):
    p=a.log_softmax(-1);q=b.log_softmax(-1)
    m=t.logaddexp(p,q)-0.6931471805599453
    return .5*((p.exp()*(p-m)).sum(-1)+(q.exp()*(q-m)).sum(-1))
def unit(x):return F.normalize(x,dim=-1)
def logits(w,x):return F.linear(oracle.rms(x)*w['ln_f.weight'],w['ff_out.weight'])
def tail(w,i,x,y):
    # Multiple edits of final position, preserving earlier keys/values.
    b,l,_=x.shape; n=y.shape[0]
    h=x.expand(n,-1,-1,-1).contiguous().clone()
    h[:,:,-1]=y
    return layers(w,h.flatten(0,1),i)[:,-1].view(n,b,384)
