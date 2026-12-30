"""Precision controls and signed ranking on the eligible population."""
import torch as t


def set_population(mask):
    global eligible, ids, M, pool
    eligible = mask.bool()
    ids = eligible.flatten().nonzero().flatten()
    M=len(ids)
    pool=t.stack([t.nn.functional.pad(t.where(ids//1536==i)[0],(0,1536-int(eligible[i].sum())),value=M) for i in range(16)])

if "req" in globals():
    pilot = req["mode"] == "precisionpilot"
    set_population(eligible)

def read(k):
    f,desc=inputs['obs'+str(k)]
    wire0=wire['update' if k else 'zero']
    block=4194304
    lo=wire0['N']['offset']//block*block
    c=wire0['C']
    end=((c['offset']+c['bytes']+block-1)//block)*block
    buf=bytearray(os.pread(f,end-lo,lo))
    assert len(buf)==end-lo
    for i in range(0,len(buf),block):
        assert sha(memoryview(buf)[i:i+block])==desc['chunks'][(lo+i)//block]
    return buf,lo
def inputs_at(ks):
    with ThreadPoolExecutor(4) as executor:
        queue=deque(executor.submit(read,k) for k in ks[:8])
        for i,k in enumerate(ks):
            b,lo=queue.popleft().result()
            if i+8<len(ks):queue.append(executor.submit(read,ks[i+8]))
            gpu=t.frombuffer(b,dtype=t.uint8).cuda()
            def get(name,n):
                off=wire['update' if k else 'zero'][name]['offset']-lo
                return gpu[off:off+4*n*U].view(t.float32).view(n,U)[:,ids].double()
            yield k,len(b),get('N',64),get('D',64),get('C',32)
def paired(a,b):
    def task(x,y):return t.cat([(x[::2]-x[1::2]),y[:16]-y[16:]])
    ref=task(a,b)
    return t.stack([ref,task(a.bfloat16().double(),b.bfloat16().double()),
      task(a.half().double(),b.half().double()),ref.bfloat16().double(),ref.sign()])
def ranked(x):
    # Variants, paired hosts, units. Average and sign gates separately per task.
    parts=[];voted=[]
    for lo,h in [(0,8),(8,16),(16,24),(24,32),(32,48)]:
        u=x[:,lo:h:2];v=x[:,lo+1:h:2]
        a=u.mean(1);b=v.mean(1)
        n=4 if lo==32 else 2
        parts.append(a)
        voted.append((a*b>0)&((a[:,None]*u>0).sum(1)>=n)&((b[:,None]*v>0).sum(1)>=n))
    scores=t.stack(parts,1)
    gate=t.stack(voted,1)
    absolute=t.nn.functional.pad(scores.abs().float(),(0,1),value=-1)[:,:,pool]
    order=absolute.argsort(dim=-1,descending=True,stable=True)[...,:17]
    values=absolute.gather(3,order)
    tie=values[:,:,:,15]==values[:,:,:,16]
    index=pool.expand(5,5,-1,-1).gather(3,order[:,:,:,:16])
    overlap=(index[:,:,:,:,None]==index[:1,:,:,None,:]).any(-1).double().mean((2,3))
    chosen=index.flatten(2)
    signed=(ids[chosen]+1)*scores.gather(2,chosen).sign().long()*gate.gather(2,chosen)
    return signed.short(),overlap,tie.double().mean(2)
def natural(n,prev):
    v=t.stack([n,n.bfloat16().double(),n.half().double()])
    def budget(y):
        base=(w@y[0].square()).sum()
        return t.stack([((w@(a-y[0]).square()).sum()/base).sqrt() for a in y])
    def same(y):
        return (y==y[:1]).double().mean(1)
    mu=w@n
    z=n-mu
    var=w@z.square()
    skew=div(w@z.pow(3),var.pow(1.5))
    kurt=div(w@z.pow(4),var.square())
    measure=t.stack([budget(v),same(v.argmax(1)),same(v.argmin(1)),
      budget(v-prev) if prev is not None else T([t.nan]*3),
      quant(skew),quant(kurt),quant((w@n.abs()).square()/var.add(mu.square()))])
    return v,measure
def events(v,j):
    # Reorder by physical address then W. Capture only stable runs of at least three observed W.
    a,b=t.where(v!=0)
    code=v[a,b].long()
    key=(code.abs()-1)*N+T(vis,I)[a]
    order=key.argsort()
    key=key[order];sign=code[order].sign()
    i=t.cat([ar(1),t.where((key.diff()!=1)|(sign.diff()!=0)|(key[:-1]//N!=key[1:]//N))[0]+1])
    end=t.cat([i[1:]-1,T([len(key)-1],I)])
    use=end-i>=2
    i=i[use];end=end[use]
    y=t.stack([key[i]//N,key[i]%N,key[end]%N,sign[i]],1)
    ref=arr('tile-runs'+str(j),t.int32).view(-1,6).long()
    ref=ref[ref[:,2]-ref[:,1]>=2,:4]
    def sort(a):
        # Distinguish reversed signs even if the apparent time is close.
        idx=((a[:,0]*2+(a[:,3]>0).long())*(N+4)+a[:,1]+2)
        s=idx.argsort()
        return idx[s],a[s]
    z,yy=sort(y);w0,rr=sort(ref)
    assert (z.diff()>0).all() and (w0.diff()>0).all()
    pos=t.searchsorted(z,w0)
    ix=pos.clamp_max(len(z)-1)
    starts=z[ix]==w0
    exact=starts&(yy[ix,2]==rr[:,2])
    close0=starts|((z[ix]-w0).abs()<=1)|((z[(pos-1).clamp_min(0)]-w0).abs()<=1)
    joint=exact&((rr[:,1]+(-rr[:,1])%20<=rr[:,2])|(rr[:,2]==N-1))
    return t.stack([T(len(ref),I),T(len(y),I),exact.sum(),starts.sum(),close0.sum(),joint.sum()])
def run(ks):
    prior=None;prev=-2;pairs0=None;service=[];events0=[];ranks=[];power=[];n0=[];nb=0
    tic=clock()
    stored=t.empty((len(ks),5,5,256),device=dev,dtype=t.int16)
    for i,(k,size,n,l,c) in enumerate(inputs_at(ks)):
        st=clock();nb+=size
        x=paired(l,c)
        z,overlap,tie=ranked(x)
        if prev+1!=k:prior=None;pairs0=None
        prior,stats=natural(n,prior)
        if pairs0 is not None:
            y=x[:4]-pairs0
            result=t.stack([t.stack([q.square().mean((1,2)),q.mean(1).square().mean(1),
                (q-q[:1]).square().mean((1,2))],1) for q in y.split([8,8,8,8,16],1)])
            power.append(result)
        if pilot or i%251==0:
            assert t.isfinite(x).all() and t.isfinite(prior).all()
            q=ar(M)[::127]
            for mode,typ in enumerate([t.float32,t.bfloat16,t.float16]):
                a=t.cat([l[::2,q],c[:16,q]]).to(typ).double()
                b=t.cat([l[1::2,q],c[16:,q]]).to(typ).double()
                assert t.equal(x[mode,:,q],a-b)
            assert (overlap[0]==1).all()
        prev=k;pairs0=x[:4].clone();stored[i]=z
        ranks.append(t.stack([overlap,tie]));n0.append(stats)
        if (i+1)%1024==0:tick('precision '+str(i+1))
        if pilot:t.cuda.synchronize();service.append(clock()-st)
    t.cuda.synchronize();elapsed=clock()-tic
    report=dict(seconds=elapsed,bytes=nb,dates=len(ks),projection=elapsed*len(vis)/len(ks),peak=t.cuda.max_memory_reserved(),service=dist(T(service)))
    if pilot:return report,stored
    assert len(power)==25164
    x=t.stack(ranks);y=t.stack(n0);p=t.stack(power)
    for name,mat in [('selection',x),('resolution',y),('sensitivity',p)]:
        commit(name,memoryview(mat.cpu().numpy()).cast('B'))
    for i in range(5):
        u=t.stack([events(stored[:,i,j],j) for j in range(5)])
        if i==0:
            assert t.equal(u[:,0],T([161057,167889,168119,168089,140892],I))
            assert (u[:,:5]==u[:,:1]).all()
        events0.append(u)
        tick('representation '+str(i))
    m=p.mean(0)
    report.update(roster=x.mean(0),episodes=t.stack(events0),natural=quant(y),change=m,coherent=m[:,:,1]/m[:,:,0],
        distortion=(m[:,:,2]/m[:,:1,0]).sqrt(),seconds_total=clock()-tic)
    return report,None
if pilot:
    allowed=timescope(31)
    spans=[int(allowed[(allowed-k).abs().argmin()]) for k in [0,14526,29021]]
    ks=[q for k in spans for q in range(k,k+32)]
    a,x=run(ks);b,y=run(ks)
    assert t.equal(x,y)
    save('precisionpilot',dict(first=a,repeat=b))
else:save('precision',run(vis)[0])
