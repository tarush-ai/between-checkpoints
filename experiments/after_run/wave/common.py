import sys,os,json,time,hashlib,io,math,zlib,resource
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
clock=time.perf_counter
begin=clock()
data=json.load(sys.stdin)
inputs=data['ins']
req=data['req']
assert __debug__
sys.path.insert(0,str(Path.cwd().parent/'deps'))
import torch as t
assert t.cuda.is_available() and t.cuda.get_device_name()=='NVIDIA H100 NVL' and t.cuda.device_count()==1
t.set_grad_enabled(False)
t.backends.cuda.matmul.allow_tf32=False
t.use_deterministic_algorithms(True,warn_only=True)
dev='cuda'
F=t.float64
I=t.long
def T(x,dtype=F):return t.tensor(x,dtype=dtype,device=dev)
def ar(n):return t.arange(n,device=dev)
def sha(b):return hashlib.sha256(b).hexdigest()
def raw(n):
    f,h=inputs[n]
    b=os.pread(f,os.fstat(f).st_size,0)
    assert sha(b)==h
    return b
def doc(n):return json.loads(raw(n+'.json'))
def arr(n,dtype=t.float32):
    b=raw(n)
    if n.endswith('.z'):b=zlib.decompress(b)
    return t.frombuffer(bytearray(b),dtype=dtype).cuda()
def tick(label):
    t.cuda.synchronize()
    assert t.cuda.max_memory_reserved()<8*2**30
    print(label,round(clock()-begin,2),t.cuda.max_memory_reserved(),resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,flush=True)
def clean(x):
    if isinstance(x,t.Tensor):return clean(x.tolist())
    if isinstance(x,float) and not math.isfinite(x):return None
    if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)):return [clean(v) for v in x]
    return x
def put(name,b):
    with open(name,'xb') as f:f.write(b);f.flush();os.fsync(f.fileno())
    assert sha(Path(name).read_bytes())==sha(b)
def save(name,x):
    tick(name)
    put('public-'+name+'.json',json.dumps(clean(x),allow_nan=False,separators=(',',':')).encode())
def binary(name,x):
    put('public-'+name+'.z',zlib.compress(x.float().contiguous().cpu().numpy().tobytes(),1))
def div(a,b):return t.where(b>0,a/b,t.nan)
def quant(x,axis=0):
    return t.nanquantile(x.double(),T([.025,.5,.975]),dim=axis)
def dist(x):
    x=x.flatten().double()
    x=x[x.isfinite()]
    if not x.numel():return dict(n=0)
    return dict(n=x.numel(),mean=x.mean(),q=t.quantile(x,T([0,.025,.5,.975,1])))
def corr(x,y,dim=0):
    a=x-x.mean(dim,keepdim=True);b=y-y.mean(dim,keepdim=True)
    return div((a*b).sum(dim),a.norm(dim=dim)*b.norm(dim=dim))
def rand(shape):return t.rand(shape,device=dev,dtype=F,generator=g)
def signs(shape):return (rand(shape)>=.5).double()*2-1
def whole(ok,length):
    s=t.nn.functional.pad((~ok).long().cumsum(0),(1,0))
    return s[length:]==s[:-length]
def close(a,b,eps=1e-10):
    assert a.shape==b.shape and t.allclose(a,b,rtol=1e-9,atol=eps,equal_nan=True),'independent comparison'
def regions():
    return [(0,N),(0,9685),(9685,19369),(19369,N)]
def timescope(lag,lo=0,hi=29053):
    return whole(ok[lo:hi],lag+1).nonzero().flatten()+lo
g=t.Generator(device=dev).manual_seed(61981226)
meta=doc('dataset');N=meta['terminal']+1
assert N==29053
A=ar(N)
S=dict(zip(meta['series'],arr('series.bin',F).view(-1,N)))
ok=S['damage_B9H0'].isfinite()
eligible=T(meta['availability'],t.bool)
assert ok.sum()==25265 and eligible.sum()==23521
names=['B9H0','B8H5','B9H2','B8H0']
families=['copy','logp','TV']
arms=[slice(0,4),slice(4,9),slice(9,14)]
X=t.stack([S['damage_'+n] for n in names]+[S[k+'_'+str(i)] for k in ['nats','tv'] for i in range(5)],1)
assert t.equal(X.isfinite(),ok[:,None].expand_as(X))
interval=T(doc('copy-intervals')['rows'])
left,right=interval[:,:2].T.long()
dt=right-left
j=ar(21)
ix=t.minimum(left[:,None]+j,right[:,None])
inside=(j>0)&(j<dt[:,None])
frac=j[None,:]/dt[:,None].double()
assert ok[ix].all() and len(left)==1147
def residual(y):
    return (y-y[:,0:1]-(y[:,-1:]-y[:,0:1])*frac[:,:,None]).masked_fill(~inside[:,:,None],0)
def metrics(y):
    delta=y.diff(dim=1)
    v=delta.abs().sum((1,2))
    h=v-(y[:,-1]-y[:,0]).abs().sum(1)
    r=residual(y)
    z,q=r.abs().amax(2).masked_fill(~inside,-1).max(1)
    return t.stack([left,right,v,h,z,left+q],1)
def hosts():
    m=arr('copy.bin').view(N,6,32).double()
    d=m[:,0:1]-m[:,[1,2,3,5]]
    n=arr('natural.bin').view(N,5,64,2).double()
    s=arr('successor.bin').view(N,1,64).double()
    w=T(doc('examples')['weights'])
    return [(d[:,:,:16]-d[:,:,16:],t.ones(16,device=dev,dtype=F)/16),(s-n[...,0],w),(n[...,1],w)]
def edge4():
    return arr('heads.bin').view(2,192,N)[0,[108,101,110,96]].T.double()
lags=[1,2,4,5,8,10,16,20,32,40,64,80,100,120,160,240,480,960]
put('job.json',json.dumps(req).encode())
tick('ready')
