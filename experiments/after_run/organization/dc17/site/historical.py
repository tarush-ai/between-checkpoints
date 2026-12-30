"""Read hash-checked files from the input descriptor map."""
import os,sys,hashlib,math,json,time,contextlib,io
from pathlib import Path
import torch as t
from experiments.after_run.organization.dc_v1.learning import restore
from experiments.after_run.organization.dc_v1.integration import bindings as b
from types import SimpleNamespace

sha=lambda x:hashlib.sha256(x).hexdigest()
digest=b.digest
DEV="cuda:0"

def raw(key):
    f,pin=inputs[key]
    h=pin if isinstance(pin,str) else pin["sha256"]
    n=os.fstat(f).st_size
    assert n<=2_000_000_000
    data=os.pread(f,n,0)
    assert len(data)==n and sha(data)==h
    return data
def doc(key):return json.loads(raw(key))

def snapshot(k,source=None):
    assert k in dates
    s=doc("state"+str(k))
    data=bytearray(raw("snap"+str(k))) if source is None else source
    assert s["sha256"]==inputs["snap"+str(k)][1]["sha256"] and s["meta"]["update"]==k
    gpu=t.frombuffer(data,dtype=t.uint8).cuda()
    off=0
    out={}
    for name,kind,shape,size in s["layout"]:
        if name.startswith(("model/","m1/","m2/","aux/")):
            assert kind in ("float32","int32","float64","int64") and name not in out
            assert size==math.prod(shape)*(8 if kind.endswith("64") else 4)
            out[name]=gpu[off:off+size].view(getattr(t,kind)).view(shape)
        off+=size
    assert (off+31)//32*32==len(gpu)==s["bytes"]
    assert sum(k.startswith("model/") for k in out)==99 and (len(out)==396)==(s["tier"]=="full")
    return out,s["meta"]

def archival():
    wire=doc("wire")["update"]
    buf=t.frombuffer(bytearray(raw("observation")),dtype=t.uint8).cuda()
    def read(k,dtype=t.float32):
        spec=wire[k]
        j=spec["offset"]
        return buf[j:j+spec["bytes"]].view(dtype).view(spec["shape"])
    return dict(E=read("E"),A2=read("A2"),CE=read("CE"),M=read("M",t.uint8).bool(),
                clip=read("T512",t.uint8).flatten()[:256].view(t.float64)[:7])

