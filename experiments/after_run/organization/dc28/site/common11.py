import os,sys,time,json,io,importlib,hashlib,struct
from pathlib import Path
import torch as t
import historical as h
D="cuda:0"
F=t.float64
I=t.long
SITE=Path(__file__).absolute().parent
sys.path.insert(0,str(SITE.parent))
import policy
sys.path.pop(0)
stage=os.environ["DC_WAVE_STAGE"]
key=os.environ["DC_KEY"]
def T(x,dtype=F):return t.tensor(x,dtype=dtype,device=D)
def ar(n):return t.arange(n,device=D)
def gen(n):return t.Generator(device=D).manual_seed(n)
def at(n,seed):return t.randperm(n,generator=gen(seed),device=D)
def tick():
    t.cuda.synchronize()
    if Path("STOP").exists(): raise InterruptedError("Local stop requested")
    return time.perf_counter()
def rank(x):
    x=x.double()
    a=x.unsqueeze(-1)
    return (a>x.unsqueeze(-2)).sum(-1).double()+.5*(a==x.unsqueeze(-2)).sum(-1)
def cov(x,y):return ((x-x.mean(-1,True))*(y-y.mean(-1,True))).mean(-1)
def corr(x,y):return cov(x,y)/(cov(x,x)*cov(y,y)).sqrt().clamp_min(1e-100)
def rho(x,y):return corr(rank(x),rank(y))
def quant(x,q=(0,.05,.5,.95,1)):
    return t.quantile(x.double(),T(q))
def slots(layer,n=32):
    m=T(h.doc('dataset')['availability'],t.bool).view(16,1536)[layer].nonzero().flatten()
    assert len(m)==1470+(layer==8)
    return m[at(len(m),611300+layer)[:n]]
def visible():return T(h.doc("dataset")["availability"],t.bool).view(16,1536)
def prior(k):
    return t.load(io.BytesIO(h.raw("prior"+k)),map_location=D,weights_only=True)
def obs(k,packet=None):
    wire=h.doc("wire")["update" if k else "zero"]
    raw=bytearray(h.raw("obs"+str(k))) if packet is None else packet
    def obj(name):
        offset=wire[name]["offset"]
        n=struct.unpack_from("<I",raw,offset)[0]
        return json.loads(raw[offset+4:offset+4+n])
    header=obj("header")
    assert header["step"]==header["post"]==k and header["mode"]=="P5" and not header["O"]
    assert header["present"]==[True]*5 and header["pre"]==(k-1 if k else None)
    if k:
        meta=obj("T")
        assert meta["accepted"] and meta["before"]==k-1 and meta["after"]==k
        assert meta["T_l"]["cursor"]==96*k and meta["T_l"]["tokens"]==196608*k
    buf=t.frombuffer(raw,dtype=t.uint8).cuda()
    def get(field):
        spec=wire[field]
        dt=dict(f32=t.float32,i64=I,u32=t.int32,bool8=t.uint8,bytes=t.uint8)[spec["dtype"]]
        j=spec["offset"]
        return buf[j:j+spec["bytes"]].view(dt).reshape(spec["shape"])
    return get
def weights(k):
    a=t.frombuffer(bytearray(h.raw("weights"+str(k))),dtype=t.float32).cuda()
    w={};j=0
    for name,dt,shape,n in h.doc("layout"+str(k)):
        assert dt=="float32" and name.startswith("model/transformer.")
        w[name.removeprefix("model/transformer.")]=a[j:j+n//4].view(shape)
        j+=n//4
    assert j==len(a) and a.isfinite().all()
    if stage!="project":
        assert len(w)==99
        if stage not in policy.physical:
            for n in ('wte.weight','ff_out.weight'):w[n]=w[n][:50280]
    return w
def pack(a):
    if t.is_tensor(a):return a.detach().tolist()
    if isinstance(a,dict):return {str(k):pack(v) for k,v in a.items()}
    if isinstance(a,(list,tuple)):return [pack(v) for v in a]
    return a
def emit(tag,data):
    print("DATA",tag,json.dumps(pack(data),allow_nan=False,separators=(",",":")),flush=True)
def runstage(s=None):
    global output
    tick()
    mod=importlib.import_module(stage+"17")
    output=mod.run(s)

