"""Local record framing, atomic writes and manifest validation."""
import os, re, struct
from pathlib import Path
from v3 import canonical,parse,require,pin,sha,step,tier,extent,SIZE
from reader import CHUNK,chunks

def namespace(run,binding):
    require(re.fullmatch(r'q-[a-z0-9-]{8,48}',run) and pin(binding),'qualification namespace')
    if run.startswith('q-prod240-'):
        require(re.fullmatch(r'q-prod240-[0-9a-f]{16}-[0-9]{5}',run),'production namespace')
        return f'production/{run}/{binding}/'
    return f'qualification/{run}/{binding}/'

def durable(path,raw):
    path=Path(path)
    tmp=path.with_name(path.name+'.'+os.urandom(8).hex())
    with tmp.open('xb') as f:
        f.write(raw)
        f.flush()
        os.fsync(f.fileno())
    try:
        os.link(tmp,path)
    finally:
        tmp.unlink()
    d=os.open(path.parent,os.O_RDONLY)
    try: os.fsync(d)
    finally: os.close(d)

def intent(binding,input_pin,physical,k,origin,ns):
    require(pin(binding) and pin(input_pin) and step(k)>0 and 0<=origin<k,'intent')
    return struct.pack('<32s32s8Q',bytes.fromhex(binding),bytes.fromhex(input_pin),physical,k-1,k,k,96*(k-1),393216*(k-1),origin,ns)
def receipt(mask,record,packet,k,ns,stage=5,status=0,flags=2047,reason=0):
    require(0<=stage<=5 and (status or (stage==5 and flags==2047 and reason==0)),'receipt')
    pins=[mask,record,packet]
    for i,h in enumerate(pins):
        require(pin(h) and (h!='0'*64 or (status and stage<[1,3,5][i])),'absent pin')
    return struct.pack('<32s32s32s2Q4I',*(bytes.fromhex(h) for h in pins),ns,96*step(k),stage,status,flags,reason)

def descriptor(raw):
    return dict(size=len(raw),sha256=sha(raw),chunks=chunks(raw))

def manifest(run,binding,k,parent,reference,parts):
    namespace(run,binding)
    require(pin(parent) and pin(reference),'pins')
    kind=tier(k)
    wanted={'observation':extent(k)}
    if SIZE[kind]: wanted.update(snapshot=SIZE[kind],state=None)
    require(wanted.keys()==parts.keys(),'parts')
    for name,target in wanted.items():
        row=parts[name]
        n=row['size']
        require(set(row)=={'size','sha256','chunks'} and type(n) is int and (n==target if target else 0<n<=500000)
                and pin(row['sha256']) and len(row['chunks'])==(n+CHUNK-1)//CHUNK and all(map(pin,row['chunks'])),'part')
    return dict(version=3,run=run,binding=binding,step=k,pre=k-1 if k else None,post=k,tier=kind,
                previous=parent,reference=reference,parts=parts)

def validate_manifest(raw,run,binding,k,parent,reference):
    m=parse(raw)
    require(canonical(manifest(run,binding,k,parent,reference,m['parts']))==raw,'manifest mismatch')
    return m
