"""Session is the inferential unit. All numerical estimates on the CUDA device."""
from pathlib import Path
import torch as t
import json
D='cuda'
def T(x):return t.as_tensor(x,dtype=t.float64,device=D)
def scalar(x):return float(x)
def quant(x):return t.quantile(x.flatten(),T([0,.5,.95,.99,1])).tolist()
def summary(x):
    return dict(mean=float(x.mean()),min_p50_p95_p99_max=quant(x),sum=float(x.sum()))
def tail(z,df):
    return t.special.gammainc(df/2,z/2)
def solve(a,b,f,target):
    lo=t.full_like(target,a)
    hi=t.full_like(target,b)
    for _ in range(44):
        m=(lo+hi)/2
        v=f(m)<target
        lo=t.where(v,m,lo)
        hi=t.where(v,hi,m)
    return (lo+hi)/2
def student(n,grid):
    # P[(Z+lambda)/sqrt(V/df)>q] via the independent chi-square CDF.
    df=(n-1).view(-1,1)
    z=((t.arange(grid,device=D,dtype=t.float64)+.5)*(20/grid)-10).view(1,-1)
    w=(-z.square()/2).exp()*(20/grid)/T(2*t.pi).sqrt()
    def prob(q,delta):
        a=(z+delta).clamp_min(0)/q
        return (tail(df*a.square(),df)*w).sum(1,keepdim=True)
    q=solve(.01,10,lambda x:1-prob(x,0),df*0+.95)
    assert (prob(q,0)-.05).abs().max()<1e-8
    return q.flatten(),lambda delta:prob(q,delta.view(-1,1)).flatten()
def inference(rate):
    v=(rate[:,1]/rate[:,0]).log()
    assert v.shape==(6,)
    sd=v.std()
    assert sd>0
    df=T([5])
    up=sd*(df/solve(.0001,10,lambda x:tail(x,df),T([.05]))).sqrt()[0]
    margin=-T(.99).log()
    n0=((T(1.64485362695+1.28155156554)*t.stack([sd,up])/margin).square()).ceil()
    # Evaluate the exact curve near its crossing. Expand if needed.
    seq=t.arange(2,2*max(12,int(n0.max())+6),device=D,dtype=t.float64)
    assert seq.numel()<=4096
    def evaluate(seq,grid):
        pieces=[]
        for n in seq.split(32):
            q,fn=student(n,grid)
            pieces.append(t.stack([n,q,fn(margin*n.sqrt()/sd),fn(margin*n.sqrt()/up)],1))
        return t.cat(pieces)
    curve=evaluate(seq,4096)
    assert 2.01504<curve[4,1]<2.01506
    assert t.all(curve[1:,2:]>=curve[:-1,2:]-1e-6)
    raw=t.stack([curve[curve[:,i]>=.9,0].min() for i in [2,3]])
    design=(raw/6).ceil()*6
    ids=t.unique(t.cat((raw-1,raw,design,T([6]))).clamp_min(2))-2
    fine=evaluate(seq[ids.long()],16384)
    assert (curve[ids.long()]-fine).abs().max()<1e-5
    assert t.equal(curve[ids.long(),2:]>=.9,fine[:,2:]>=.9)
    crit=fine[fine[:,0]==6,1][0]
    lb=(v.mean()-crit*sd/T(6).sqrt()).exp()
    return dict(log_ratios=v.tolist(),sd_log=float(sd),upper_sd=float(up),geometric=float(v.mean().exp()),
        lower=float(lb),above_99=bool(lb>.99),raw_pairs=raw.tolist(),balanced_pairs=design.tolist(),
        normal_approx=n0.tolist(),curve_n_q_power_conservative=fine.tolist())
def ledger(x):
    L,d,h,f,V,S=16,384,12,1536,50304,2047
    def flops(m,c,targets):
        P=m*(c+1)/2
        return dict(projections=6*m*L*(4*d*d+3*d*f),head=6*targets*d*V,causal=12*L*d*P,
           rms=m*33*(13*d+4),nonlinear=m*L*13*f,rotary_residual=m*L*16*d,
           scores=L*h*(9*P+m),scatter=m*d,loss=(5*V+2)*targets)
    terms=flops(x,S,x)
    padded=flops(x*0+96*2048,2048,x*0+96*2047)
    return {k:float(v.sum()) for k,v in terms.items()},sum(terms.values()),sum(padded.values())
def pilot(docs):
    halves=[]
    rows=[]
    clocks=[]
    saves=[]
    endpoints=[]
    for i in range(12):
        key=f'aa-r1/{i:02d}-native'
        a=docs[key+'.result.json']
        b=docs[key+'.json']
        s=a['item']
        assert s==b['item'] and b['exit']==0 and b['reason'] is None and s['pair']==i//2
        assert s['warm']==20 and s['steps']==260 and s['mode']=='baseline'
        assert len(a['rows'])==260 and [z[0] for z in a['rows']]==list(range(s['parent']+1,s['parent']+261))
        assert [z['step'] for z in a['saves']]==list(range(s['parent']+20,s['parent']+261,20))
        assert [z['tier'] for z in a['saves'][1:]]==['weights']*10+['full','weights']
        if i%2:
            prev=halves[-1]
            assert all(prev[n]==a[n] for n in ('environment','endpoint','origin','graph'))
            assert [z['snapshot'] for z in prev['saves']]==[z['snapshot'] for z in a['saves']]
            assert s['label']!=prev['item']['label'] and s['parent']==prev['item']['parent']
        halves.append(a)
        rows.append(a['rows'][20:])
        saves.extend(a['saves'][1:])
        clocks.append([a['elapsed'],a['peak'],a['reserved'],a['drain'],b['end']-b['start'],b['sampled_MiB'],b['start'],b['end']])
    assert len({a['item']['parent'] for a in halves})==6 and len({a['environment'] for a in halves})==1
    raw=T(rows)
    assert t.equal(raw[::2,:,:2],raw[1::2,:,:2]) and (raw[:,:,1]%2047==0).all()
    assert t.isfinite(raw).all() and raw[:,:,2:].min()>=0
    elapsed,peak,reserve,drain,proc,sampled,start,end=T(clocks).T
    assert (start[1:]>end[:-1]).all()
    assert ((raw[:,:,6].sum(1)-elapsed).abs()<.02).all()
    budget=835.5e12
    terms,useful,padded=ledger(raw[:,:,1])
    numerator=useful.sum(1)
    valid=raw[:,:,1].sum(1)
    tokens=T(96*2048*240)
    tr=raw[:,:,3].sum(1)
    save=raw[:,:,5].sum(1)
    check=raw[:,:,4].sum(1)
    a_idx=t.tensor([[i,i+1] if halves[i]['item']['label']=='A' else [i+1,i] for i in range(0,12,2)],device=D)
    results={}
    for name,wall in dict(trainer=tr,common=tr+save,all=elapsed,process=proc).items():
        rate=numerator/wall/budget
        total=wall.sum()
        out=dict(MFU=float(numerator.sum()/total/budget),executed=float(padded.sum()/total/budget),
            proxy=float(6*76394880*12*tokens/total/budget),nonembedding=float(6*(76394880-50304*384)*12*tokens/total/budget),
            token_rate=float(12*tokens/total),valid_per_s=float(valid.sum()/total),seconds=float(total),
            GPUh_B=float(1e9*total/12/tokens/3600),by_session=rate.tolist(),
            seconds_per_step=float(total/2880),paired=inference(rate[a_idx]))
        results[name]=out
    mat={}
    for typ in ('weights','full'):
        g=[a for a in saves if a['tier']==typ]
        r=T([[a['bytes'],a['elapsed'],a['write']['bytes'],a['write']['total_s'],a['write']['d2h_s'],a['write']['fsync_s'],
              a['write']['serialize_s'],a['write']['read_h2d_s'],a['write']['pinned_buffer'],a['capture']['pending'],a['capture']['copy_check_ms']] for a in g])
        mat[typ]=dict(count=len(g),verified_MB_s=float(r[:,0].sum()/r[:,1].sum()/1e6),
            **{n:summary(x) for n,x in zip('bytes elapsed filebytes service d2h fsync serialize readback pinned pending copycheck_ms'.split(),r.T)})
    assert raw[:,:,5][:,19::20].min()>.05
    first=(numerator[::2]/elapsed[::2])/(numerator[1::2]/elapsed[1::2])
    pair_elapsed=end[1::2]-start[::2]
    byage=raw[:,:,0].min(1).values
    return dict(metrics=results,useful=terms,useful_total=float(numerator.sum()),executed_total=float(padded.sum()),
        valid=float(valid.sum()),roles=[a['item'] for a in halves],log_order_1_2=first.log().tolist(),
        all_minus_trainer=float(numerator.sum()/budget*(1/elapsed.sum()-1/tr.sum())),
        relative_loss=float(1-tr.sum()/elapsed.sum()),save_fraction=float(save.sum()/elapsed.sum()),
        check_fraction=float(check.sum()/elapsed.sum()),pair_elapsed=summary(pair_elapsed),
        sessions=dict(elapsed=elapsed.tolist(),pp=peak.tolist(),train=tr.tolist(),save=save.tolist(),check=check.tolist(),valid=valid.tolist()),
        pair_hours=float((end[-1]-start[0])/6/3600),save=mat,span=float(end[-1]-start[0]),
        io_rate=float(T([i['write']['bytes'] for i in saves]).sum()/elapsed.sum()/1e6),
        **{n:summary(x) for n,x in zip('peak reserved drain process sample_MiB data trainer parity checkpoint step'.split(),
            [peak,reserve,drain,proc,sampled,*raw[:,:,2:].unbind(2)])})
def run(cfg):
    docs=json.loads(Path('previous.json').read_bytes())
    assert set(docs)==set(cfg['pins'])
    if cfg['mode']=='power':return pilot(docs)
    if cfg['mode']=='profile':
        from profiles18 import summarize
        return summarize(docs)
    if cfg['mode']=='aggregate':
        from aggregate18 import run as calculate
        return calculate(docs)
    assert cfg['mode']=='audit'
    from audit18 import audit
    return audit(docs)
