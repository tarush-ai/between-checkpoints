"""Question committed after the index and the nine workload results. No cross-window pairing."""
import json,torch as t
from index24 import check,run as compare
from metrics18 import T
PIN='5123e0908a8e3b15024b0db929e5ae5f7e66e9eff0292908088ec61b0d911d70'
def crossings(x):
    # Per address and history, count sustained switches in each direction.
    # Require a larger middle jump than either same-side one-step movement.
    z=x.double()
    jumps=z.diff(dim=2).abs()
    clean=jumps[:,:,1]>jumps[:,:,[0,2]].amax(2)
    neg=z.signbit()
    rising=neg[:,:,:2].all(2)&~neg[:,:,2:].any(2)
    falling=~neg[:,:,:2].any(2)&neg[:,:,2:].all(2)
    return t.stack([(rising&clean).sum(-1),(falling&clean).sum(-1)],-1)
def truth(x):
    a,b,c,d=x.double().unbind(2)
    code=sum((v.view(t.int64)<0).long()*(2**i) for i,v in enumerate([a,b,c,d]))
    keep=(abs(c-b)>abs(a-b)) & (abs(c-b)>abs(c-d))
    return ((code[...,None]==t.tensor([3,12],device='cuda'))&keep[...,None]).sum(-2)
def run(item,grant):
    key='index-r1/00-stats.result.json'
    assert grant[key][1]==PIN
    prev=json.loads(check(grant,key))
    assert len(prev['tests'])==9 and prev['file']==grant['index'][1]
    tests=compare(item,grant,last=(prev,crossings,truth))['tests']
    rows=prev['tests']+tests
    assert [r['query'] for r in rows]==list(range(1,11)) and all(r['oracle'] and not r['errors'] for r in rows)
    modes=['step','index','range','resident']
    cost=T([[r['seconds'][m] for m in modes] for r in rows])
    build=T([0,prev['build_s'],prev['range_build_s'],prev['range_build_s']])
    cumulative=cost.cumsum(0)+build
    io=T([[r['bytes'][m][0] for m in modes] for r in rows]).sum(0)+T([0,prev['build_read'],prev['range_read'],prev['range_read']])
    def timed(x):return dict(zip(modes,x.tolist()))
    def first(i):
        q=(cumulative[:,1]<cumulative[:,i]).nonzero().flatten()
        return int(q[0])+1 if q.numel() else None
    ans=dict(totals=timed(cumulative[-1]),construction=timed(build),first_direct=timed(cost[0]),
        buffered_mean=timed(cost[1:].mean(0)),warm_median=timed(cost[1:].median(0).values),
        crossover={m:first(i) for i,m in enumerate(modes) if i!=1},read_bytes=timed(io),
        wins=bool(cumulative[-1,1]<cumulative[-1,0]),cumulative=[timed(v) for v in cumulative],
        wins_range=bool(cumulative[-1,1]<cumulative[-1,2]),wins_cache=bool(cumulative[-1,1]<cumulative[-1,3]),
        index_bytes=prev['bytes']+prev['meta_bytes'],range_bytes=prev['range_bytes'],cache_bytes=prev['step_cache_bytes'])
    return dict(tests=tests,economics=ans,prior=PIN,rule='NNPP and PPNN signed patterns with dominant central jump')
