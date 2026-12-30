"""CUDA only. Local reads, transport and SHA verification are host I/O."""
import os,json,time,hashlib,io
from pathlib import Path
clock=time.perf_counter
beg=clock()
assert __debug__
M=json.loads(Path('benchmeta.json').read_bytes())
import torch as t
import torch.nn.functional as F
assert t.cuda.is_available() and t.cuda.device_count()==1 and t.cuda.get_device_name()=='NVIDIA H100 NVL'
t.backends.cuda.matmul.allow_tf32=False
t.backends.cudnn.allow_tf32=False
gpu='cuda'
sync=t.cuda.synchronize
def log(*a):print('PERF',*a,flush=True)
def save(**products):
    values={k:v if isinstance(v,str) else json.dumps(v,separators=(',',':'),allow_nan=False) for k,v in products.items()}
    with open('result.json','x') as f:
        json.dump(dict(key=M['key'],passed=True,products=values),f,allow_nan=False)
        f.flush();os.fsync(f.fileno())
def checked(key):
    f,h,size=M['inputs'][key]
    a=clock();buf=os.pread(f,size,0);b=clock()
    assert len(buf)==size and hashlib.sha256(buf).hexdigest()==h
    return buf,dict(bytes=size,read=b-a,hash=clock()-b)
def snap(k):
    a=clock()
    doc=json.loads(checked(str(k)+'/state')[0])
    buf,st=checked(str(k)+'/snapshot')
    assert doc['meta']['update']==k and doc['sha256']==M['inputs'][str(k)+'/snapshot'][1]
    s=clock()
    raw=t.frombuffer(bytearray(buf),dtype=t.uint8).cuda()
    sync();st['host_copy_h2d']=clock()-s
    offset=0; tensors={}
    for n,d,shape,length in doc['layout']:
        tensors[n]=raw[offset:offset+length].view(getattr(t,d)).reshape(shape)
        offset+=length
    assert (offset+31)//32*32==len(buf)
    st['total']=clock()-a
    return tensors,doc['meta'],st
def weights(k):
    ten,_,st=snap(k)
    w={n[len('model/transformer.'):]:x for n,x in ten.items() if n.startswith('model/transformer.')}
    assert len(w)==99
    return w,st
def pack(name):
    return t.load(io.BytesIO(checked(name)[0]),map_location=gpu,weights_only=True)
def stats(v):
    x=t.as_tensor(v,dtype=t.float64,device=gpu)
    return dict(n=len(v),lo=float(x.min()),median=float(x.quantile(.5)),p90=float(x.quantile(.9)),hi=float(x.max()),mean=float(x.mean()))

