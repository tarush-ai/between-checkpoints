"""Choose a fixed fallback and freeze prospective schedules before any held service."""
import os,json,hashlib,torch as t
from metrics18 import T
def load(grant):
    out={}
    for name,(fd,pin) in grant.items():
        raw=os.pread(fd,os.fstat(fd).st_size,0)
        assert hashlib.sha256(raw).hexdigest()==pin
        out[name]=json.loads(raw)
    for k,d in out.items():
        if '.result.' in k:
            r=out[k.replace('.result','')]
            assert r['item']==d['item'] and r['exit']==0 and r['reason'] is None
    return {k:d for k,d in out.items() if '.result.' in k}
def run(item,grant):
    docs=load(grant)
    dev=[];matrix=[];pilots=[];canary=[]
    for k,d in sorted(docs.items()):
        if k.startswith('resident-'):dev.append(d['group'])
        if d['item'].get('observer')=='test-matrix':matrix.extend(d['trials'])
        if k.startswith('tap-'):pilots.append(d)
        if k.startswith('canary-'):canary.append(d)
    assert len(dev)==3 and len(matrix)==252 and len(pilots)==6 and len(canary)==2
    for bank in [*dev,pilots,canary]:
        for q in ('endpoint','parent','bank','proof'):
            assert all(x[q]==bank[0][q] for x in bank),q
        rec=[x['records'] for x in bank if x['records']]
        if rec:assert all(r==rec[0] for r in rec)
    choices=['0-0','1-0','1-1','2-0','2-1','4-0','4-1']
    layout=[list(map(int,x.split('-'))) for x in choices]
    rows=[{a['item']['observer']:a for a in p} for p in dev]
    cost=T([[r[a]['wall_s'] for a in choices] for r in rows])
    peak=T([[r[a]['peak'] for a in choices] for r in rows])
    assert peak.max()<80e9
    fixed=int(cost.sum(0).argmin())
    # Paired matrix ratios normalized to serial. Shrink phase results towards whole-step costs.
    overall=cost.mean(0)/cost[:,0].mean()
    risk=cost.std(0)/cost.mean(0)
    decisions={};mixed=[];heuristic=[]
    for field in ('F','E'):
        for phase in ('projection','attention','rotary','backward'):
            stats=[]
            for n,lag in layout:
                sub=[r for r in matrix if (r['field'],r['phase'],r['streams'],r['lag'])==(field,phase,n,lag)]
                assert len(sub)==3
                stats.append([[q['J'],q['p99'],q['trainer'],q['T'],q['O']] for q in sub])
            a=T(stats)
            j,tail,end,trainer,solo=a.mean(1).T
            score=.35*overall+.45*j/j[0]+.10*tail/tail[0]+.10*end/end[0]+.05*risk
            pick=int(score.argmin())
            decisions[field+'/'+phase]=dict(choice=choices[pick],matched_best=choices[int(j.argmin())],cost=score.tolist(),
                heuristic=choices[1 if (j[1]<j[0]) else 0],serial_best=bool(j.argmin()==0))
    for field in ('F','E'):
        for layer in range(16):
            phase=('projection' if layer<15 else 'rotary') if field=='F' else ('backward' if layer else 'attention')
            d=decisions[field+'/'+phase]
            for v,key in [(mixed,'choice'),(heuristic,'heuristic')]:v.append(layout[choices.index(d[key])])
    ids=t.randint(len(choices),(32,),generator=t.Generator(device='cuda').manual_seed(231201),device='cuda')
    random=t.tensor(layout,device='cuda')[ids].tolist()
    return dict(item=item,choices=choices,fixed=choices[fixed],cost=cost.tolist(),decisions=decisions,
        policies=dict(mixed=mixed,heuristic=heuristic,random=random),dev_packet_equal=True,proof_equal=True,compared=18,
        forecasts={'90M':'New shapes. Prefer fixed '+choices[fixed]+' pending matrix.','150M':'Predict more serial decisions on saturated projections. Refresh memory and parity.'})
