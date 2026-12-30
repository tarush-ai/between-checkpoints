"""Provenance gate. Only this stage sees cross-split source fingerprints."""
from spec import *
import torch as t
G='cuda'
def gpu(x,dtype=t.long):
    return t.tensor(x,dtype=dtype,device=G)
def ar(n):
    return t.arange(n,device=G)
def rng(name):
    return t.Generator(device=G).manual_seed(int.from_bytes(
        hashlib.sha256(f'{SEED}/{name}'.encode()).digest()[:8],'big'))
def record(path,x):
    # Serialize already-computed summaries only. Undefined cells are explicit.
    import math
    def plain(y):
        if t.is_tensor(y): return plain(y.tolist())
        if isinstance(y,dict): return {str(k):plain(v) for k,v in y.items()}
        if isinstance(y,(list,tuple)): return [plain(v) for v in y]
        if isinstance(y,float) and not math.isfinite(y): return 'NA'
        return y
    publish(path,canonical(plain(x)))
def put(p,x):
    path=Path(p)
    tmp=path.with_suffix('.partial')
    with open(tmp,'xb') as f:
        t.save(x,f); f.flush(); os.fsync(f.fileno())
    need(not path.exists(),'collision')
    tmp.rename(path)
    return digest(path)
def get(p):
    return t.load(p,map_location=G,weights_only=True)
def tokens(k):
    b=bytearray(Path('input',k).read_bytes())
    x=(t.frombuffer(b,dtype=t.int16).to(G).long() & 65535).view(-1,2048)
    need(x.shape==(RANGES[k][1]//4096,2048) and (x<50280).all(),'source shape/id')
    return x

def distinct(key):
    order=key.argsort(stable=True)
    return order[t.cat((key.new_ones(1,dtype=t.bool),key[order].diff()!=0))]
def unique(x):
    need(t.unique(x).numel()==x.numel(),'duplicate')
def valid(y,ids,width):
    need(y.shape[-1]==width and (y[...,-1]==ids[...,None]).all(),'span or label')
def fingerprint(x):
    # Same sequence always has the same modular polynomial. A collision excludes a host.
    return ((x+1)*t.full((x.size(-1),),1000003,dtype=t.long,device=G).cumprod(0)).sum(-1)
def prepare(k,seen_doc,seen_pre,excluded):
    a=tokens(k)
    x=a.flatten()
    i=ar(len(x)); col=i%2048
    eos=a==50279
    left=t.where(eos,i.view_as(a),-1).cummax(1).values.flatten()
    right=t.where(eos,i.view_as(a),len(x)).flip(1).cummin(1).values.flip(1).flatten()
    bounded=(left>=0)&(right<len(x))&(x!=50279)
    special=(x==1)|(x==50279)|t.isin(x,excluded)
    last=t.where(special,i,-1).cummax(0).values
    pos=i-left
    # Hash the complete document, independent of its span-relative start.
    powers=t.full((2048,),1000003,dtype=t.long,device=G).cumprod(0)
    acc=((x+1)*powers[pos.clamp(0,2047)]).cumsum(0)
    tags=acc[(right-1).clamp_min(0)]-acc[left.clamp_min(0)]
    ok=bounded&(pos>=16)&(i-last>=16)
    bins=(pos>=64).long()+(pos>=256).long()
    stats=dict(total=len(x),partial=(~bounded).sum(),bounded=bounded.sum(),
               short=(bounded&(pos<16)).sum(),special=(bounded&(pos>=16)&~ok).sum(),
               raw={},cells={},offset=RANGES[k][0]//2,clock='packed token; zero based')
    r=gpu(ROWS)
    for w in range(2):
        for v in range(7):
            for side in range(2):
                tok=r[w,v,side]
                stats['raw'][f'{w}.{v}.{side}']=t.stack([(x==tok).sum(),(ok&(x==tok)).sum()])
    used=seen_doc
    prior=seen_pre
    chosen=[]
    missing=[]
    def sample(name,ix,n,width):
        nonlocal used,prior
        # Random occurrence within doc, then uniform distinct eligible documents.
        g=rng(k+'/'+name)
        ix=ix[t.randperm(len(ix),generator=g,device=G)]
        docs=len(distinct(left[ix])) if len(ix) else 0
        if len(ix): ix=ix[~t.isin(tags[ix],used)]
        count=len(ix)
        # Block 15 preceding tokens for scored rows. Also check first 15 of long inputs.
        for end in sorted(set((1,width-15))):
            parts=x.unfold(0,15,1)[ix-end-14]
            if len(ix): ix=ix[~t.isin(fingerprint(parts),seen_pre)]
        free_prefix=len(ix)
        if len(ix): ix=ix[distinct(tags[ix])]
        take=ix[t.randperm(len(ix),generator=g,device=G)[:n]]
        stats['cells'][name]=dict(bounded_documents=docs,free_occurrences=count,after_prefix=free_prefix,
                                  eligible_distinct=len(ix),required=n,taken=len(take))
        if len(take)<n: missing.append(name)
        used=t.cat((used,tags[take]))
        for end in sorted(set((1,width-15))):
            prior=t.cat((prior,fingerprint(x.unfold(0,15,1)[take-end-14])))
        chosen.append(take)
        return take
    def window(j,width):
        y=x.unfold(0,width,1)[j-width+1]
        need(((j-left[j]>=width)&(right[j]//2048==left[j]//2048)&(j-last[j]>=width)).all(),'span')
        return y
    support={}
    # Unconditional natural sample first. Never screen it for word occurrence.
    if k in ('A','B'):
        for w in range(2):
            j=sample(f'support{w}',i[bounded&(pos==64)&(i-last>=64)],128,64)
            h=window(j,64)
            support[w]=(h.flatten()[:,None]==r[w,:,0]).sum(0)
    natural={}
    for w,v in ((1,1),(0,1),(1,0),(0,0)):
        for side in (0,1):
            pool=i[ok&(x==r[w,v,side])]
            natural[w,v,side]=t.cat([sample(f'nat.{w}.{v}.{side}.{b}',pool[bins[pool]==b],q,16)
                                      for b,q in enumerate(Q)])
    edit={}; freq={}
    for w in range(2):
        for v in range(1 if k in ('A','B') else 2):
            edit[w,v]=t.cat([sample(f'edit.{w}.{v}.{b}',i[ok&(bins==b)],q,16)
                             for b,q in enumerate(Q)])
        if k in ('A','B') or (k=='D' and w==0):
            n=128 if k in ('A','B') else 2
            freq[w]=sample(f'long.{w}',i[ok&(pos>=24)&(i-last>=24)],n,24)
    j=t.cat(chosen)
    unique(tags[j])
    stats.update(missing=missing,docs=left[j]+stats['offset'],eos=right[j]+stats['offset'],
                 final=j+stats['offset'],bin=bins[j],tag=tags[j],original=x[j],fresh=support,
                 group_order=list(stats['cells']),prefix_prior=len(seen_pre))
    put(Path('audit')/(k+'.pt'),stats)
    record('audit/'+k+'.json',{n:v for n,v in stats.items() if n not in
            ('docs','eos','final','bin','tag','original')})
    if not missing:
        def edited(j,ids,width):
            h=window(j,width)
            y=h.repeat(len(ids),2,1,1)
            y[...,-1]=ids[...,None]
            valid(y,ids,width)
            need((y[...,:-1]==h[:,:-1]).all(),'intervention')
            return y
        data=[]
        for w in range(2):
            nidx=t.stack([t.stack([natural[w,v,s] for s in range(2)]) for v in range(2)])
            nat=window(nidx,16)
            valid(nat,r[w,:2,:2],16)
            full=k in ('A','B')
            ej=t.stack([edit[w,0 if full else v] for v in range(6 if full else 2)])
            ed=t.cat([edited(h,r[w,v:v+1,:2],16) for v,h in enumerate(ej)])
            d=dict(nat=nat,edit=ed,nidx=nidx+stats['offset'],eidx=ej+stats['offset'])
            if w in freq:
                d.update(long=edited(freq[w],r[w,6:,:2],24),lidx=freq[w]+stats['offset'])
            data.append(d)
        put(Path('vault' if k in ('A','B') else 'open')/(k+'.pt'),data)
    return used,prior,missing

def gate(excluded):
    d=p=ar(0)
    errors={}
    for k in SPLITS:
        d,p,m=prepare(k,d,p,excluded)
        if m: errors[k]=m
    if errors: event('unsupported',cells=errors)
    need(not errors,'quota')
