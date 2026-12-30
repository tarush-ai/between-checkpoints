pilot=req['mode']=='mpilot'
units=ids//1536
counts=eligible.sum(1)
beginnings=counts.cumsum(0)-counts
clusters=[t.where(units==j)[0] for j in range(16)]
pad=t.stack([t.nn.functional.pad(j,(0,1536-len(j)),value=M) for j in clusters])
def stacklayers(x):
    return t.nn.functional.pad(x,(0,1))[...,pad]
def spanmask(k,h):return k>=h and k<N and all(z in visible for z in range(k-h,k+1))
def norm(x):return t.nn.functional.normalize(x.double(),dim=-1)
def err(a,b):return (a.double()-b.double()).abs().amax()
def grid():
    z=timescope(31)
    ranges=[int(z[(z-k).abs().argmin()]) for k in [0,14526,29021]]
    return sorted({k for a in ranges for k in range(a,a+32)}|{k for k in (0,2880,2881,29052) if k in visible})
def timed(fn,*args):
    t.cuda.synchronize();tic=clock()
    out=fn(*args)
    t.cuda.synchronize()
    return out,clock()-tic
def label(x):
    return t.stack([x[a].double().nanmean() for a in clusters])
def flatnum(x):
    return t.stack([x[j].mean() for j in clusters])
def finite(x):
    assert x.isfinite().all()
    return x
def cpuinfo():
    return dict(peak=t.cuda.max_memory_reserved(),rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
def foldmask():
    ranked=arr('successor.bin').view(N,64)[0].double()
    finite(ranked)
    difficulty=t.empty(64,device=dev,dtype=I)
    rnd=t.empty_like(difficulty)
    for j in (0,1):
        index=ar(64)[j::2]
        difficulty[index[ranked[index].argsort(stable=True)]]=ar(32)//4
        rnd[index[rand((32,)).argsort()]]=ar(32)//4
    return t.stack([ar(64)//8,difficulty,rnd])
def analysis_parts(k):
    buf=fetch(k)
    get,p=decode(k,buf)
    return p
def chart(x):return dict(n=len(x),mean=x.double().nanmean(0),q=quant(x))
