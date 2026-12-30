"""Read hash-checked files from the input descriptor map."""
import os,sys,hashlib,math,json,time,contextlib,io
from pathlib import Path
import torch as t
sha=lambda data:hashlib.sha256(data).hexdigest()
def raw(key):
    f,pin=inputs[key]
    h=pin if isinstance(pin,str) else pin["sha256"]
    n=os.fstat(f).st_size
    assert n<=2_000_000_000
    data=os.pread(f,n,0)
    assert len(data)==n and sha(data)==h
    return data
def doc(key):return json.loads(raw(key))

