M=len(ids)
indices=timescope(1)+1
klist=ar(len(indices))[t.linspace(0,len(indices)-1,96,device=dev).round().long()]
idx=t.searchsorted(T(vis,I),indices[klist])
roster=arr('tile-selection',F).view(len(vis),2,5,5)
motion=arr('tile-sensitivity',F).view(len(indices),5,4,3)
levels=arr('tile-resolution',F).view(len(vis),7,3)
def read(k):
    raw0=fetch(k)
    def panel(off,n):return t.frombuffer(raw0,dtype=t.float32,count=U*n,offset=off).view(n,U).cuda().index_select(1,ids).double()
    return t.cat([panel(a,n) for a,n in zip(([11206880,17793248,30378208] if k else [1179872,7766240,20351200]),[64,64,32])])
def rounding(x):
    y=x.float().contiguous().view(t.int32).long()
    # BF16 rounds at the lower 16 bits of a binary32 value, with ties to even.
    a=(((y+32767+((y>>16)&1))>>16)<<16).int().view(t.float32).double()
    _,power=t.frexp(x)
    step=t.ldexp(t.ones_like(x),(power-11).clamp_min(-24))
    b=(x/step).round()*step
    assert t.equal(a,x.bfloat16().double()) and t.equal(b,x.half().double())
    return t.stack([x,a,b])
def groups(x):
    return [x[:,i:i+16:2]-x[:,i+1:i+16:2] for i in [64,80,96,112]]+[x[:,128:144]-x[:,144:160]]
def relative(x):
    err=x-x[:1]
    return ((err.square()*w[None,:,None]).sum((1,2))/(x[0].square()*w[:,None]).sum()).sqrt()
def overlap(x):
    f=t.stack([a[:,0::2].sum(1) for a in x],1)
    chosen=[];ties=[]
    for q in range(16):
        loc=ids//1536==q
        values,index=f[:,:,loc].abs().float().sort(dim=-1,descending=True,stable=True)
        selected=index[:,:,:16]
        mask=t.zeros_like(values,dtype=t.bool)
        mask.scatter_(2,selected,True)
        chosen.append((mask&mask[:1]).sum(2))
        ties.append(values[:,:,15]==values[:,:,16])
    return t.stack([t.stack(chosen).sum(0).double()/256,t.stack(ties).double().mean(0)])
def evaluate():
    errors=[]
    for j,o in zip(klist.tolist(),idx.tolist()):
        k=vis[o]
        assert k==int(indices[j]) and vis[o-1]==k-1
        a=rounding(read(k-1));b=rounding(read(k))
        raw0=relative(b[:,:64]);delta=relative((b-a)[:,:64])
        close(raw0,levels[o,0]);close(delta,levels[o,3])
        before=groups(a);after=groups(b)
        check=overlap(after)
        assert t.equal(check,roster[o,:,:3])
        values=[]
        for x,y in zip(before,after):
            d=y-x
            values.append(t.stack([d.square().mean((1,2)),(d.sum(1)/d.size(1)).square().mean(1),(d[:1]-d).square().mean((1,2))],1))
        table=t.stack(values)
        close(table,motion[j,:,:3])
        errors.append(t.stack([(table-motion[j,:,:3]).abs().max(),(raw0-levels[o,0]).abs().max(),(delta-levels[o,3]).abs().max()]))
        if len(errors)%32==0:tick('arithmetic '+str(len(errors)))
    return dict(dates=indices[klist],maxerr=t.stack(errors).amax(0))
def intervals():
    ref=[]
    for j in range(5):
        v=arr('tile-runs'+str(j),t.int32).view(-1,6)
        ref.append((v[:,2]-v[:,1]>=2).sum())
    # Ordered rows are the four changed formats of the immutable precision receipt.
    counts=T(req['observed_precision'],I)
    assert t.equal(t.stack(ref),counts[0,:,0]) and (counts[:,:,0]==counts[:1,:,0]).all()
    assert (counts[:,:,2]<=counts[:,:,3]).all() and (counts[:,:,3]<=counts[:,:,4]).all()
    assert (counts[:,:,2]<=counts[:,:,1]).all()
    both=t.stack([counts[:,:,2].double()/counts[:,:,0],counts[:,:,2].double()/counts[:,:,1],
        counts[:,:,3].double()/counts[:,:,0],counts[:,:,4].double()/counts[:,:,0],
        counts[:,:,5].double()/counts[:,:,0]],2)
    return dict(rates=both,pass95=(both[:,:,:2]>=.95).all(2))
save('resolution',dict(check=evaluate(),performance=intervals(),bydate=quant(levels),peak=t.cuda.max_memory_reserved()))
