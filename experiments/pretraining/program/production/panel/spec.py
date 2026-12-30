"""Frozen inputs and transport. No provider credentials here."""
from pathlib import Path
import hashlib, json, os, time
STEPS = (2500,15000,29052)
PARITY = (285,295,2500,3750,5000)
SPLITS = ('D','C1','C2','A','B')
START = dict(zip(SPLITS,(20000,20200,20400,20600,20800)))
RANGES = {'legacy':(8000*393216,160*4096),**{k:(v*393216,64*393216) for k,v in START.items()}}
MODELS = {str(s)+'.pt':305614111 for s in sorted(set(STEPS+PARITY))}
WORDS = ('the','to')
ROWS = (((253,285,1141,722),(380,432,99,98),(510,562,60,60),(783,2469,12,12),
         (3003,49647,1,1),(9707,49647,1,1),(253,13,4662,4784)),
        ((281,273,668,621),(936,3212,6,6),(1916,3212,6,6),(1992,6794,5,5),
         (5935,45772,2,2),(7058,49647,1,1),(281,285,2766,2939)))
SITES = (((443,1),(675,1)),((210,-1),(564,1)))
Q = (32,48,48)
U = 24576
SEED = 619801
def need(ok, why):
    if not ok: raise ValueError(why)
def canonical(x):
    return json.dumps(x,separators=(',',':'),sort_keys=True,allow_nan=False).encode()
def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        while chunk:=f.read(4<<20): h.update(chunk)
    return h.hexdigest()
def verify(p,n,h):
    need(Path(p).stat().st_size==n and digest(p)==h,'identity')
def publish(p,data):
    p=Path(p)
    temp=p.with_suffix('.partial')
    with open(temp,'xb') as f:
        f.write(data); f.flush(); os.fsync(f.fileno())
    need(not p.exists(),'overwrite')
    temp.rename(p)
def event(name,**kw):
    print(canonical(dict(event=name,utc=time.time(),**kw)).decode(),flush=True)
