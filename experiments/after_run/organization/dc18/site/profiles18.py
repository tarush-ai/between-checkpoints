"""Report paired descriptive timing differences. No session-level test on profile data."""
import torch as t
from metrics18 import T,summary
def summarize(docs):
    by={}
    profiles=[]
    micro=[]
    for key,d in docs.items():
        if not key.endswith('native.result.json'):continue
        arm=d['arm']
        parent=d['item']['parent']
        assert len(d['rows'])==20 and d['item']['mode']=='diagnostic'
        assert [a['k'] for a in d['rows']]==list(range(parent+1,parent+21))
        if arm=='trace':
            profiles+=d['profiles']
        if arm=='micro':
            x=d['micro']
            micro.append({**x,'large_D2H':summary(T(x['full_staging']['transfers_ms'])[:,0]),'timing':{n:dict(cuda=summary(T(a)[:,0]),wall=summary(T(a)[:,1])) for n,a in x['timing'].items()}})
        assert arm not in by.setdefault(parent,{})
        by[parent][arm]=d
    for p,block in by.items():
        for name in ('environment','endpoint','origin'):
            assert len({x[name] for x in block.values()})==1
        assert {'bare','noop','resident','p5'}<=block.keys()
    def describe(arm):
        data=[b[arm] for b in by.values()]
        rows=[r for x in data for r in x['rows'][4:]]
        names=data[0]['format']
        times=T([r['ms'] for r in rows])
        marks=rows[0]['marks']
        assert all(r['marks'].keys()==marks.keys() for r in rows)
        stages={k:dict(host=summary(T([r['marks'][k][0] for r in rows])),
                       event=summary(T([r['marks'][k][1] for r in rows]))) for k in marks}
        assert t.isfinite(times).all()
        pairs=times.reshape(len(data),16,-1).mean(1)
        return dict(steps=len(rows),epochs=list(by),fields=names,windows=pairs.tolist(),
            commits=[x['replacements'] for x in data],peak=summary(T([x['peak'] for x in data])),
            timers={k:summary(x) for k,x in zip(names,times.T)},intervals=stages)
    g={a:describe(a) for a in ['bare','noop','resident','p5']}
    base=T(g['bare']['windows'])[:,-1]
    for arm,r in g.items():
        x=T(r['windows'])
        r.update(overhead_fraction=(x[:,-1]/base-1).tolist(),added_ms=(x[:,-1]-base).tolist(),
                 relative_rate=float(base.sum()/x[:,-1].sum()),before_storage=float(base.sum()/x[:,-3].sum()))
    summaries=[]
    for p in profiles:
        m=T([x[1:] for x in p])
        tags=[x[0] for x in p]
        def select(part):
            idx=[i for i,k in enumerate(tags) if part.lower() in k.lower()]
            return m[idx].sum(0).tolist() if idx else []
        def top(i):
            return [p[k] for k in m[:,i].topk(min(16,len(p))).indices.tolist()]
        summaries.append(dict(self_cpu=top(1),self_device=top(2),
             operations={k:select(k) for k in ['synchronize','cudaLaunchKernel','aten::item','cudaMemcpy','cross_entropy','flash','clip','argmax']}))
    return dict(arms=g,profiles=summaries,micro=micro)
