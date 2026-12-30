"""Single-role worker dispatch. Only the aggregate is eligible for return."""
import torch as t, os, time, importlib, hashlib, json
from pathlib import Path
import historical as h
def save(name,report,private,seconds):
    from common11 import pack
    report=dict(mode=name,seconds=seconds,**report)
    if private is not None:
        with open('private.pt','xb') as f:
            t.save(private,f);f.flush();os.fsync(f.fileno())
        p=Path('private.pt')
        assert p.stat().st_size<1_300_000_000
        report.update(private20=h.sha(p.read_bytes()),size=p.stat().st_size)
    return pack(report)
def execute(item):
    x=json.loads(Path('grant.json').read_bytes())
    h.inputs,h.dates=x['inputs'],x['dates']
    import common11 as c
    assert c.key==item['mode']
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    start=c.tick()
    assert c.visible().sum()==23521
    m=importlib.import_module(item['mode']+'20')
    report,private=m.run(item)
    return save(item['mode'],report,private,c.tick()-start)
