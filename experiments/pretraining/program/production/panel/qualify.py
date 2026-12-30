from datax import *
import panel01, oracle, observer
from collections import Counter
from contextlib import contextmanager
CALLS=Counter()
def sync():
    t.cuda.synchronize()
    return time.monotonic()
@contextmanager
def timed(tag):
    t.cuda.reset_peak_memory_stats()
    start=sync()
    CALLS.clear()
    try: yield
    finally:
        event('boundary',stage=tag,seconds=sync()-start,calls=dict(CALLS),
              peak=t.cuda.max_memory_allocated(),reserved=t.cuda.max_memory_reserved())
def run(w,x,head=None,lane='teacher',factors=None):
    CALLS[f'{lane}/{len(x)}x{x.size(1)}/{head}']+=1
    if lane=='teacher': return oracle.teacher(w,x,head)
    return observer.forward(w,x,lane,head,factors)

def weights(step):
    state=get(Path('input')/f'{step}.pt')
    need(len(state)==99 and all(isinstance(k,str) and v.is_cuda and v.dtype==t.float32
                                for k,v in state.items()),'model type')
    entries=[[['str',k],['tensor',str(v.dtype),list(v.shape),
              hashlib.sha256(v.contiguous().view(t.uint8).cpu().numpy()).hexdigest()]]
             for k,v in state.items()]
    entries.sort(key=lambda z:canonical(z[0]))
    typed=hashlib.sha256(canonical(['dict',entries])).hexdigest()
    need(typed==json.loads(Path('semantic.json').read_bytes())[str(step)],'semantic')
    w=observer.normalized(state)
    shape={'wte.weight':(50304,384),'ff_out.weight':(50304,384),'ln_f.weight':(384,)}
    for b in range(16):
        for k,s in dict(attn_norm=(384,),ff_norm=(384,),att_proj=(1152,384),
                        attn_out=(384,384),ff_proj=(3072,384),ff_out=(384,1536)).items():
            shape[f'blocks.{b}.{k}.weight']=s
    need({k:tuple(v.shape) for k,v in w.items()}==shape,'shape')
    need(t.stack([t.isfinite(v).all() for v in w.values()]).all(),'nonfinite weights')
    return w
def bad(fn,expected):
    try: fn()
    except ValueError as e:
        need(str(e)==expected,'wrong fault')
        event('rejected',predicate=expected)
        return
    raise RuntimeError('fault escaped '+expected)
def fields(z):
    a,n,e=z
    d=dict(last=a,n=n,mean=n[1].mean(1),positive=(n[1]>0).float().mean(1))
    if e is not None: d['edge']=e
    return d
def discrepancy(a,b):
    need(a.keys()==b.keys() and all(a[k].shape==b[k].shape for k in a),'field shape')
    return {k:(a[k]-b[k]).abs().amax() for k in a}
def check(name,err,isolated=False):
    peak=t.stack(list(err.values())).max()
    need(t.isfinite(peak),'nonfinite')
    if peak>1e-4:
        event('mismatch',field=name,values={k:v.item() for k,v in err.items()},isolated=isolated)
        need(isolated,'singleton or archived call')
    return err
def pair(w,lane,size,heads):
    x=lane['ids']
    read=w['ff_out.weight'][lane['target']]-w['ff_out.weight'][lane['foil']]
    out={}
    for head in [None]+heads:
        errors=[]; last=[]
        for h in x.split(size):
            a=fields(run(w,h,head))
            b=fields(run(w,h,head,'science'))
            err=discrepancy(a,b)
            err['sign']=(a['n'].sign()!=b['n'].sign()).float().amax()
            errors.append(check('paired',err))
            last.append(t.stack((a['last'],b['last'])))
        m=(t.cat(last,1)*read).sum(-1)
        l,r=m.chunk(2,1)
        gap=l-r
        if head is None: base=gap
        cost=base-gap
        err={k:y.diff(dim=0).abs().max() for k,y in dict(margin=m,gap=gap,cost=cost).items()}
        for k,y,c in [('threshold',cost,.25),('ordering',m,0.),('gap_sign',gap,0.)]:
            err[k]=((y[0]>=c)!=(y[1]>=c)).float().max()
        out[str(head)]=dict(fields=errors,checks=check('margin',err),margin=m,gap=gap,cost=cost)
    return out
def diagn(w,x):
    a=fields(run(w,x))
    factors=[]
    b=fields(run(w,x,None,'science',factors))
    err=discrepancy(a,b)
    gate,up=[t.stack(z) for z in zip(*factors)]
    prod=t.nn.functional.silu(gate)*up
    err['quadrant']=((gate.sign()*up.sign())!=a['n'].sign()).float().max()
    err['signed']=(prod-a['n']).abs().max()
    err['gather']=(run(w,x,None,'search')[1]-a['n'][:,:,-1]).abs().max()
    repeat=discrepancy(a,fields(run(w,x)))
    need(t.stack(list(repeat.values())).max()==0,'repeat')
    f=a['n']
    witness=t.stack([z.flatten()[f.abs().argmin()] for z in (f,gate,up)])
    out=dict(err=check('new',err),repeat=repeat,zero=(f==0).sum(),near=(f.abs()<1e-4).sum(),
             witness=witness,quadrants=t.stack([((gate.sign()==i)&(up.sign()==j)).sum()
                     for i in (-1,0,1) for j in (-1,0,1)]))
    def diagnostic(z):
        delta=(z.float()-f).abs().max()
        need(t.isfinite(delta),'precision')
        return dict(maximum=delta,sign=(z.sign()!=f.sign()).sum(),zero=(z==0).sum(),dtype=str(z.dtype))
    with t.autocast('cuda',dtype=t.bfloat16):
        low=run(w,x)[1]
    out.update(amp=diagnostic(low),storage=diagnostic(f.bfloat16()),
               reduction=(f.mean(2)-f.double().mean(2)).abs().max())
    # Changing the future token cannot alter earlier products.
    y=x.clone()
    y[:,-1]=(x[:,-1]+17)%50252
    need(t.equal(f[:,:,:-1],run(w,y)[1][:,:,:-1]),'future')
    original=t.cat((x,y)); changed=original.clone(); changed[1,0]=(changed[1,0]+1)%50252
    def singles(rows): return t.cat([run(w,z)[1][:,:,-1] for z in rows.split(1)],1)
    s0,s1=singles(original),singles(changed)
    need(t.equal(s0[:,0],s1[:,0]) and not t.equal(s0[:,1],s1[:,1]),'canary')
    grouped=run(w,original,None,'search')[1]
    out['group']=check('batch2',dict(delta=(s0-grouped).abs().max(),
        flip=(s0.sign()!=grouped.sign()).float().max()),True)
    return out
def qualify(weights_by_step):
    x=tokens('legacy')
    core=panel01.build(x)
    a=t.rand((64,50252),device=G,generator=t.Generator(device=G).manual_seed(11915)).topk(38,dim=1).indices+2
    intact=t.cat((t.full_like(a[:,:1],50279),a[:,:24],a[:,:12]),1)
    broken=intact.clone(); broken[:,-12:]=a[:,24:36]
    old=dict(ids=t.cat((intact,broken)),target=a[:,12].repeat(2),foil=a[:,36].repeat(2))
    full=t.cat((old['ids'],x[96:160,:37]))
    sel=x[48:56,:32]
    need(core['copy']['key']==13 and core['natural']['query']==35,'queries')
    put('result/parity-input.pt',dict(core=core,old=old,original=full,selector=sel.clone()))
    data=get('open/D.pt')[0]
    ids=gpu(ROWS)[0,:2,:2]
    bad(lambda:valid(data['edit'][...,:-1],ids,16),'span or label')
    bad(lambda:valid(data['edit'].flip(1),ids,16),'span or label')
    bad(lambda:unique(gpu([2,2])),'duplicate')
    bad(lambda:verify('input/legacy',160*4096,'0'*64),'identity')
    heads=[(8,5),(9,0),(8,4),(9,1)]
    for step in PARITY:
        w=weights_by_step[step]
        out=dict(copy=pair(w,core['copy'],1,heads),natural=pair(w,core['natural'],1,[]),
                 legacy=pair(w,old,64,heads))
        for label,rows,size in [('original',full,64),('selector',sel,1)]:
            big=fields(run(w,rows,None,'science'))
            checks=[]
            for idx,h in enumerate(rows.split(size)):
                a=fields(run(w,h))
                b=fields(run(w,h,None,'science'))
                chunk={k:y.narrow(int(k in ('n','edge')),idx*size,size) for k,y in big.items()}
                checks.append((check(label,discrepancy(a,b)),
                               check('grouped-'+label,discrepancy(a,chunk),True)))
            out[label]=checks
        out['diagnostics']=[diagn(w,data[k][0,0,:1]) for k in ('edit','long')]
        put(f'result/Q{step}.pt',out)
        event('parity',step=step)
