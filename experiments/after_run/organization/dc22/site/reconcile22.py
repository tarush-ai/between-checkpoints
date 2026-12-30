"""Cold third process. Execute both pathways again. Cross-check values on CUDA."""
import hashlib,json,torch as t
import score22,audit22
def pin(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,allow_nan=False,separators=(',',':')).encode()).hexdigest()
def run(item,grant):
    x=score22.run(item,grant)
    y=audit22.run(item,grant)
    checks=[]
    def same(a,b):
        checks.append([a,b])
    for key,row in x['rows'].items():
        if row['status']!='returned':continue
        assert row['exact']==y['fields'][key]['verified'] and row['checked']==y['fields'][key]['rows']
        if row['mode']!='time':continue
        second=y['times'][key]
        for i in ('rate','peak','mfu','amortized'):same(row[i],second[i])
        same(row['useful'],second['work'])
        if 'pre' in row:
            independent=y['witness'][key]
            for n in ('pre','post'):assert row[n]==independent[n]
            assert set(row['activation']+row['adjoint'])==set(independent['layers'])
            assert (row['metrics']==0)==independent['metrics_equal']
    same(x['extras']['share'],y['share'])
    for tag,g in x['groups'].items():
        q=y['pairs'][tag]
        same(g['gain'][0],q['geo'])
        same(g['median'],q['median'])
        same(g['median_reduction'],q['mem'])
        same(g['min'],q['minimum'])
        same(g['amortized'][0],q['adjusted'])
        if g['n']==3:
            for a,b in zip(g['gain'][1:],q['ci']):same(a,b)
    for k,v in x['isolated'].items():
        same(v['gain'][0],y['isolated'][k]['ratio'])
        assert v['equal']==y['isolated'][k]['matches']
    for key,p in x['extras']['profiles'].items():
        for n,u in p['phases'].items():
            number,duration=y['phases'][key][n]
            assert number==u['n']
            same(u['event_ms'],duration)
        if p['arm']!='tap':
            z=[v for k,v in p['head'].items() if not k.startswith('other')]
            amounts=t.tensor(z,dtype=t.float64,device='cuda').sum(0).tolist() if z else [0,0]
            for a,b in zip(amounts,y['fields'][key]['shift_fill_copy']):same(a,b)
    for k,u in x['extras']['rotary'].items():
        assert (u==[0,0])==y['fields'][k]['rotary_ok']
    metrics=t.tensor(checks,dtype=t.float64,device='cuda')
    dif=(metrics[:,0]-metrics[:,1]).abs()
    rel=dif/metrics[:,1].abs().clamp_min(1.)
    assert t.isfinite(metrics).all() and rel.max()<1.e-10
    return dict(verified=True,primary=pin(x),independent=pin(y),scalar_pairs=len(checks),
        groups=len(x['groups']),rows=len(x['rows']),max_scaled_error=float(rel.max()),
        tolerance=1.e-10,profiles=len(x['extras']['profiles']),operations=len(x['isolated']))
