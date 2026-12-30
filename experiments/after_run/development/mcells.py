"""Integer and low-rank controls on paired outcomes."""
import torch as t


def set_population(addresses):
    global ids, M, units, pad
    ids = addresses
    M = len(ids)
    units = ids // 1536
    clusters=[t.where(units==j)[0] for j in range(16)]
    pad=t.stack([t.nn.functional.pad(j,(0,1536-len(j)),value=M) for j in clusters])
def stacklayers(x):
    return t.nn.functional.pad(x,(0,1))[...,pad]

def avgop(groups,v):
    a=(groups[:,None,:]==ar(8)[None,:,None]).double()*v
    return a/a.sum(2,keepdim=True)
def fits(a,b,groups):
    # Weighted out-of-fold loss for change about the W at the start of a lag.
    out=[]
    for i in [0,1]:
        s=slice(i,None,2);u=slice(1-i,None,2)
        v=w[s]/w[s].sum();p=w[u]/w[u].sum()
        x=a[s];d=b[s]-x
        m=v@x;off=v@d
        z=x-m
        var=v@z.square()
        beta=(v@(z*(d-off)))/var.clamp_min(1e-24)
        good=var>1e-20+1e-12*(v@x.square())
        slope=t.where(good,beta*.5,0.)
        q=b[u]-a[u];pred=(a[u]-m)*slope+off
        res=d-off-z*slope
        a0=avgop(groups[:,s],v)
        add=(a0@res)[ar(len(groups))[:,None],groups[:,u]]
        errors=t.cat([t.stack([q,q-off,q-pred]),q[None]-pred-add])
        costs=(p@errors.square()).sum(1)
        out.append(costs)
        if pilot:
            close((errors.square()*p[None,:,None]).sum((1,2)),costs)
    return t.stack(out)
def compress(v,bits):
    mx=stacklayers(v.abs().amax(0)).amax(1)
    scale=(mx/(2**(bits-1)-1)).float().double().clamp_min(1e-30)[units]
    return (v/scale).round().clamp(1-2**(bits-1),2**(bits-1)-1)*scale
def difference(l,c):return t.cat([l[::2]-l[1::2],c[:16]-c[16:]])
def codes(l,c,P):
    ref=difference(l,c)
    xs=[ref]
    for bit in [8,12]:
        y=compress(t.cat([l,c]),bit)
        xs.append(difference(y[:64],y[64:]))
    smooth=t.cat([v.reshape(-1,2,M).mean(0).repeat(len(v)//2,1) for v in ref.split([8,8,8,8,16])])
    return t.stack(xs+[smooth,P@(P.T@ref)])
def choose(x):
    scores=[];qualify=[]
    for y in x.split([8,8,8,8,16],1):
        a=y[:,::2];b=y[:,1::2]
        z=a.mean(1)
        threshold=len(y[0])//4
        accepted=(z*b.mean(1)>0)&((z[:,None]*a>0).sum(1)>=threshold)&((z[:,None]*b>0).sum(1)>=threshold)
        scores.append(z);qualify.append(accepted)
    scores=t.stack(scores,1)
    v=t.nn.functional.pad(scores.abs().float(),(0,1),value=-1)[:,:,pad]
    order=v.argsort(dim=-1,descending=True,stable=True)
    j=pad.expand(len(x),5,-1,-1).gather(-1,order[...,:16])
    bound=v.gather(-1,order[...,[15,16]])
    tie=(bound[...,0]==bound[...,1]).double().mean(-1)
    overlap=(j[...,None]==j[:1,:,:,None,:]).any(-1).double().mean((2,3))
    at=j.flatten(2)
    selected=(ids[at]+1)*scores.gather(2,at).sign().long()*t.stack(qualify,1).gather(2,at)
    return selected.short(),overlap,tie
def sensitivity64(x,basis,draws):
    # Projections and roster loss on the same five definitions. Actual inclusion masks precede selection.
    ref=x[0];grid0=[]
    for r0 in (4,8,16):
        u=basis[:,:r0];res=u@(u.T@ref)
        grid0.append(res)
    variants=t.stack([ref,*grid0])
    _,hits,_=choose(variants)
    loss=(variants-ref).square().sum((1,2))/ref.square().sum()
    def firsthalf(x,n):
        return t.stack([v[::2][:max(1,v.shape[0]//2//n)].mean(0) for v in x.split([8,8,8,8,16])])
    def top(v):
        order=v.argsort(dim=-1,descending=True,stable=True)[...,:16]
        return pad.expand_as(v).gather(-1,order)
    base=top(t.nn.functional.pad(firsthalf(ref,1).abs().float(),(0,1),value=-1)[:,pad])
    results=[]
    for code0,n,thin,lay in draws:
        use=firsthalf(x[code0],n)
        val=t.nn.functional.pad(use.abs().float(),(0,1),value=-1)[:,pad]
        if thin:
            subset=rand((M,))<.5
            val=val.masked_fill(~t.nn.functional.pad(subset,(0,1),value=False)[pad],-1)
        ix=top(val)
        include=(ar(16)%2==lay-1) if lay else ar(16)>=0
        hit=(ix[:,:,:,None]==base[:,:,None,:]).any(-1)&include[None,:,None]
        results.append(hit.double().mean((1,2)))
    return t.stack(results),hits,loss
def cellrun(ks):
    g.manual_seed(61981223)
    groups=foldmask()
    draws=[(int(v[0]),[1,2,4][int(v[1])],int(v[2]),int(v[3])) for v in (rand((24,4))*T([5,3,2,3])).long().tolist()]
    draws.extend([(0,n,0,0) for n in [1,2,4]]+[(0,1,0,j) for j in (1,2)]+[(0,1,1,0)]*16)
    history={};basis=None;obs=[];anc=[];times=[];before=-5
    levels=[];refs=[];extra=[]
    laglist=(1,5,20,240)
    sums=t.zeros((4,2,6),device=dev,dtype=F);nlag=[0]*4
    bio=t.zeros((6,10,M),device=dev,dtype=F)
    peaks=t.full((6,M),-1.,device=dev,dtype=F)
    peakdates=t.full((6,M),-1,device=dev,dtype=I)
    runs=t.zeros((3,6,M),device=dev,dtype=I)
    lengths=t.zeros((4,3,6,M),device=dev,dtype=I)
    first=t.full_like(lengths,N)
    longest=t.zeros_like(runs)
    threshold=T([2,4,8])[:,None,None].square()
    life=T([1,3,5,20],I)[:,None,None,None]
    hist=t.empty((len(ks),5,5,256),device=dev,dtype=t.int16)
    anchorlist=set(dates+[0]) if not pilot else set(ks[::16])
    bytes0=0
    for row,(k,buf) in enumerate(stream(ks)):
        bytes0+=len(buf);get,p=decode(k,buf)
        n,l,b,c,key,ev=p
        if before+1!=k:
            history.clear();runs.zero_()
        if basis is None:
            assert k==0
            d0=difference(l,c)
            basis=t.linalg.eigh(d0@d0.T).eigenvectors.flip(1)
            close(basis.T@basis,t.eye(48,device=dev,dtype=F))
            # Exchange equal-mass hosts, keeping all power sums.
            u=d0[:8];check=u.flip(0)
            for power0 in (1,2,3,4):close(u.pow(power0).sum(0),check.pow(power0).sum(0))
            assert (u.argmax(0)!=check.argmax(0)).any()
        for j,h in enumerate(laglist):
            if k-h in history:
                sums[j]+=fits(history[k-h].double(),n,groups);nlag[j]+=1
        history[k]=n.float();history.pop(k-240,None)
        q=codes(l,c,basis[:,:8])
        chosen,over,tie=choose(q)
        hist[row]=chosen
        ratio=(q-q[:1]).square().sum((1,2))/q[0].square().sum()
        obs.append(t.cat([over,tie,ratio[:,None]],1))
        if k in anchorlist:
            s,h,y=sensitivity64(q,basis,draws)
            close(s[24],T([1]*5))
            anc.append((k,s,h,y))
            m=w@n;dv=n-m
            v=w@dv.square()
            skew=div(w@dv.pow(3),v.pow(1.5));kurt=div(w@dv.pow(4),v.square())
            grouped=avgop(groups,w)@n
            cond=grouped[ar(len(groups))[:,None],groups]
            total=w@n.square()
            measures=[m,n.abs().T@w,v,skew,kurt,w@(n>0).double(),w@(n<0).double(),div(m.square(),total)]
            measures.extend(div(w@src.square(),total) for src in cond)
            for bit in (8,12):
                rec=compress(n,bit)
                measures.extend([div(w@(rec-n).square(),total),(n.argmax(0)==rec.argmax(0)).double()])
            extra.append(quant(t.stack(measures,1)))
        diffs=[];signs=[];width=[];squares=[]
        for j,a in enumerate(p):
            weights0=w if j==0 else t.full((len(a),),1/len(a),device=dev,dtype=F)
            mu=weights0@a;ma=weights0@a.abs();s2=weights0@a.square()
            squares.append(s2);width.append(div(ma.square(),s2))
            hi=a.max(0);lo=a.min(0)
            diffs.append(t.stack([hi.indices,lo.indices]))
            signs.append(t.stack([hi.values>0,lo.values<0]))
        level=t.stack(squares);breadth=t.stack(width);which=t.stack(diffs);pol=t.stack(signs)
        if row==0:
            initial=level.clone();initial_width=breadth.clone()
        bio[:,0]+=breadth.nan_to_num()
        bio[:,1]+=breadth.isfinite()
        bio[:,2:4]+=pol
        bio[:,4]+=level
        if k==before+1:
            changes=(which!=lastwhich)&pol&lastpol
            bio[:,5:7]+=changes
            bio[:,7:9]+=(pol&lastpol)
            bio[:,9]+=((breadth-lastwidth)>0)
        peakdates=t.where(level>peaks,k,peakdates)
        peaks=t.maximum(peaks,level)
        runs=t.where((initial>0)&(level>threshold*initial),runs+1,0)
        longest=t.maximum(longest,runs)
        hit=runs[None]==life
        lengths+=hit
        first=t.where(hit&(first==N),k+1-life,first)
        levels.append(t.stack([breadth.nanmean(1),level.mean(1),pol[:,0].double().mean(1),pol[:,1].double().mean(1)]))
        lastwhich=which;lastpol=pol;lastwidth=breadth;before=k
        if row%512==0:tick('cell '+str(row))
    stats=t.stack(obs)
    episodes=[];phase=[]
    if not pilot:
        assert nlag==[25164,24760,23245,9115]
        for method in range(5):
            ep=t.stack([events(hist[:,method,j],j) for j in range(5)])
            episodes.append(ep)
        assert t.equal(episodes[0][:,0],T([161057,167889,168119,168089,140892],I))
        assert (episodes[0][:,:5]==episodes[0][:,:1]).all()
        for name,y in [('biometrics',bio),('onsets',t.where(first<N,first,-1).int()),('spells',lengths.int()),
                       ('maximum',longest.int()),('apex',peakdates.int()),('peakpower',peaks.float()),('widths',t.stack([initial_width,breadth]).float()),
                       ('movement',t.stack(levels)),('coding',stats.float())]:
            tensorfile(name,y)
    joint=t.stack([v[1] for v in anc])
    return dict(visible=len(ks),bytes=bytes0,spans=sum(k-1 not in visible for k in ks),
      nlag=nlag,gain=div(sums,sums[:,:,:1]),episodes=episodes,roster=stats.mean(0),
      sketch=t.stack([v[2] for v in anc]).mean(0),sketchloss=t.stack([v[3] for v in anc]).mean(0),
      anchors=[v[0] for v in anc],moments=t.stack(extra).mean(0),draws=draws[:24],joint=joint.mean(0),
      acquired=(lengths>0).sum(3),zero=(initial==0).sum(1),length3=quant(longest.double(),2),
      widths=quant(breadth-initial_width,1),polarity_changes=quant(bio[:,5:7],2),peak=quant(peakdates.double(),1),
      first=quant(first.double().masked_fill(first==N,t.nan),3))
