"""CUDA reductions for residual geometry, state histories and coordinate thresholds."""
import torch as t


def require(*xs):
    if not xs or not all(x.is_cuda and x.device == xs[0].device for x in xs):
        raise ValueError("same-device CUDA tensors required")


def ratio(a, b):
    require(a, b)
    return t.where(b > 0, a / b, t.nan)


def unit(x):
    return ratio(x, x.norm(dim=-1, keepdim=True))


def cent(x):
    return x - x.mean(0, keepdim=True)


def line(x, y):
    """x and y are paired [host,coordinate] incoming residual and single write.
    Extract the line from the largest centered term. Keep stored FP32 deviations.
    """
    require(x, y)
    if x.shape != y.shape or x.ndim != 2 or len(x) < 2:
        raise ValueError("unmatched hosts")
    x, y = cent(x.double()), cent(y.double())
    xx, yy = x.square().sum(), y.square().sum()
    if not t.isfinite(xx+yy) or xx <= 0 or yy <= 0:
        return x.new_full((11,), t.nan)
    e = unit(y[y.square().sum(-1).argmax()])
    # Orient by the observed write, rather than the raw gate sign.
    v, z = x @ e, y @ e
    projection = v.square().sum() / xx
    rank_error = (y-z[:, None]*e).square().sum() / yy
    c = (x*y).sum() / (xx*yy).sqrt()
    gain = (yy/xx).sqrt()
    r = ratio(v @ z, v.norm()*z.norm())
    remaining = (x+y).square().sum()/xx
    off = 1-projection
    scalar = projection-c.square()
    scale = (gain+c).square()
    pc = t.linalg.eigvalsh(x.T@x)[-1]/xx
    closure = remaining-off-scalar-scale
    return t.stack([projection,r,c,gain,off,scalar,scale,remaining,pc,rank_error,closure])


def account(parts, target):
    """[host,part,coordinate]. Gram, signed coefficients, path, closure.
    Raw means and centered effects have different denominators.
    """
    require(parts,target)
    parts,target = parts.double(),target.double()
    if parts.ndim != 3 or target.shape != parts[:,0].shape:
        raise ValueError("component axes")
    out = {}
    for label,X,Y in [('mean',parts.mean(0,True),target.mean(0,True)),
                      ('variation',cent(parts),cent(target))]:
        den = Y.square().sum()
        out[label+'Gram'] = ratio(t.einsum('hpc,hqc->pq', X,X),den)
        out[label+'Share'] = ratio(t.einsum('hpc,hc->p',X,Y),den)
        out[label+'Path'] = ratio(X.norm(dim=(0,2)).sum(),den.sqrt())
        out[label+'Error'] = (X.sum(1)-Y).abs().amax()
    return out


def cached_hosts(packet):
    """Parent hostW. Unit-only subtraction is additive accounting, never an edit."""
    first,last = packet['first'],packet['last']
    require(first,last)
    if first.shape != (128,2,4,3) or last.shape != first.shape:
        raise ValueError("host packet shape")
    info = {}
    for pos in (0,1):
        base,early,ff5,out = first[:,pos].double().unbind(1)
        x,late,ff15,post = last[:,pos].double().unbind(1)
        if not (t.allclose(base+ff5,out,rtol=1e-5,atol=5e-4)
                and t.allclose(x+ff15,post,rtol=1e-5,atol=5e-4)):
            raise ValueError("stored residuals do not close")
        parts=t.stack([base,early,ff5-early,x-out],1)
        fields=account(parts,x)
        fields['line']=line(x,late)
        # Same observed downstream direction, tested on each upstream term.
        fields['upstream']=t.stack([line(q,late) for q in (base,early,ff5,out)])
        fields['rest']=account(t.stack([x,late,ff15-late],1),post)
        for key,z in fields.items():
            if isinstance(z,dict):
                info.update({f'p{pos}_{key}_{n}':v for n,v in z.items()})
            else:
                info[f'p{pos}_{key}']=z
    return info


def population(saved):
    """Only rows actually paired with full moments have all_res and all_opt."""
    day=saved['day']
    require(day,saved['opt'],saved['all_res'],saved['all_opt'])
    support=saved['opt'][:,0,0,0,0].isfinite()
    d=day[support]
    x=saved['all_res'].double()
    o=saved['all_opt'].double()
    if x.shape != (len(d),16,384,7) or o.shape != (len(d),3,16,384,2):
        raise ValueError("full-visit count mismatch")
    # Per-coordinate time series across all depths. Do not difference over reserves.
    raw,rel,frac,start,ordinary,gain,pre=x.unbind(-1)
    drivers=t.cat([x,o[...,0].permute(0,2,3,1),o[...,1].permute(0,2,3,1)],-1)
    if not t.isfinite(drivers).all() or (d[1:]<=d[:-1]).any():
        raise ValueError("time or support")
    # Ascending midranks. Retain ties even in the threshold fraction.
    values=drivers.transpose(2,3).contiguous()
    ordered=values.sort().values
    lo=t.searchsorted(ordered,values)
    hi=t.searchsorted(ordered,values,right=True)
    ranks=(lo+hi+1).float().transpose(2,3)/2
    return dict(day=d,features=drivers.float(),midrank=ranks,
                over_half=frac>0.5,largest=rel.amax(2),base=saved['denom'][support])


def schedules(day,hit,full,visible):
    """hit [visit,target] explicit measured binary outcomes, never placeholders.
    Masks plus event dates. Adjacency requires full discovery visibility.
    """
    require(day,hit,full,visible)
    if day.ndim!=1 or hit.ndim!=2 or len(day)!=len(hit) or full.shape!=day.shape or visible.ndim!=1:
        raise ValueError("axes")
    if not (hit.dtype==t.bool and full.dtype==t.bool and visible.dtype==t.bool):
        raise ValueError("use actual Boolean observations")
    if day.dtype!=t.long or (day<0).any() or (day>=len(visible)).any():
        raise ValueError("invalid update index")
    if not (day[1:]>day[:-1]).all() or not visible[day].all():
        raise ValueError("invalid calendar")
    gap=(~visible).long().cumsum(0)
    ai=((day%1250==0)&(day<=28750))|(day==29042)|(day==29052)
    out={}
    for label,mask in [('observed',t.ones_like(day,dtype=t.bool)),('restart',full),('public',ai)]:
        s,z=day[mask],hit[mask]
        out[label+'Days']=s
        out[label+'Visits']=z
        if len(s)==0:
            continue
        dated=z & (s[:,None]>0)
        first=t.where(dated,s[:,None],t.iinfo(s.dtype).max).amin(0)
        out[label+'First']=t.where(dated.any(0),first,-1)
        ok=gap[s][1:]==gap[s][:-1]
        out[label+'Unbroken']=ok
        out[label+'Exit']=((z[:-1]&~z[1:])&ok[:,None]).sum(0)
        out[label+'Entry']=((~z[:-1]&z[1:])&ok[:,None]).sum(0)
    return out


def frozen(a0,s0,a1,s1,threshold=100.):
    """Positive [host,layer,channel] magnitudes, scale expanded to broadcast.
    class encodes 2*D10+D01, -1 if undefined. Other gates remain separate.
    """
    require(a0,s0,a1,s1)
    a0,s0,a1,s1=t.broadcast_tensors(*[x.double() for x in (a0,s0,a1,s1)])
    ok=t.stack([x.isfinite()&(x>0) for x in (a0,s0,a1,s1)]).all(0)
    a=a1.log()-a0.log()
    s=s1.log()-s0.log()
    cell=2*(a1>threshold*s0).long()+(a0>threshold*s1).long()
    return dict(valid=ok,logs=t.stack([a,s,a-s]).masked_fill(~ok,t.nan),
                cell=t.where(ok,cell,-1),before=ok&(a0>threshold*s0),after=ok&(a1>threshold*s1))


def turning(before,after):
    """Input [2,384] writer rows, from two ordered W saves."""
    require(before,after)
    x,y=unit(before.double()),unit(after.double())
    if x.shape != (2,384) or y.shape!=x.shape:
        raise ValueError("writer axes")
    delta,mid=y-x,(x+y)/2
    a,b=delta[0]@mid[1],mid[0]@delta[1]
    return t.stack([x[0]@x[1],y[0]@y[1],a,b,(y[0]@y[1])-(x[0]@x[1])-a-b])


def candidates(writer,physical,threshold=.8,tile=512):
    """Exhaustive upper triangle, both tails. Yield tiles for bounded private spooling.
    Preserve counts including empty tiles. Omitted candidates below floor are censored.
    """
    require(writer,physical)
    if writer.shape!=(len(physical),384) or not (physical[1:]>physical[:-1]).all():
        raise ValueError("eligible physical order")
    w=unit(writer.double())
    if not w.isfinite().all() or not 0<threshold<1:
        raise ValueError("direction or threshold")
    layers=physical//1536
    for j in range(0,len(w),tile):
        dots=w[j:j+tile]@w.T
        keep=layers[j:j+tile,None]<layers[None]
        i,k=t.where(keep & (dots.abs()>=threshold))
        yield dict(a=physical[j+i],b=physical[k],cosine=dots[i,k],population=keep.sum())


def discount(m,v,step,chosen):
    """[row,384] on one layer/slice. chosen may broadcast from one held-fold mask."""
    require(m,v,chosen)
    if step<=0 or chosen.dtype!=t.bool or (v<0).any() or m.shape!=v.shape:
        raise ValueError("moments")
    w=m.double().square()
    d=((v.double()/(1-.95**step)).sqrt()+1e-8).reciprocal().square()
    def mass(mask):
        return (w*mask).sum(-1),(w*d*mask).sum(-1)
    a,b=mass(chosen)
    c,e=mass(~chosen)
    odds=ratio(b*c,e*a)
    relative=ratio(ratio(b,a),ratio(e,c))
    return t.stack([ratio(a,a+c),ratio(b,b+e),odds,relative,odds-relative],-1)


def innovation(previous,current,elapsed,beta):
    require(previous,current)
    if elapsed<=0 or not 0<beta<1:
        raise ValueError("clock")
    return current.double()-beta**elapsed*previous.double()


def split_gradient(g0,gb):
    require(g0,gb)
    a,b=g0.double(),gb.double()
    return t.stack([a.square(),b.square(),2*a*b,(a+b).square()])


def slopes(x,gamma,ug,writer,selected):
    """B. Continuous formula at the input to a clean MLP. Evaluate writes
    along the normalized selected writer, with its full complement held fixed."""
    require(x,gamma,ug,writer,selected)
    x,gamma,ug,writer=[q.double() for q in (x,gamma,ug,writer)]
    if x.ndim!=2 or x.shape[1]!=384 or ug.shape!=(2,384) or selected.dtype!=t.bool:
        raise ValueError("slope axes")
    norm=(writer*selected).norm()
    if not norm>0:
        return x.new_full((len(x),7),t.nan)
    e=writer*selected/norm
    a=x@e
    b=x-a[:,None]*e
    h=b.square().sum(1)+384e-6
    D=(a.square()+h).sqrt()
    u=(ug*gamma)@e
    v=b@(ug*gamma).T
    up,gate=(384**.5*(a[:,None]*u+v)/D[:,None]).unbind(-1)
    du,dg=(384**.5*(h[:,None]*u-a[:,None]*v)/D[:,None].pow(3)).unbind(-1)
    s=gate.sigmoid()
    z=up*gate*s
    via_up=norm*du*gate*s
    via_gate=norm*up*s*(1+gate*(1-s))*dg
    return t.stack([a,z*norm,via_up,via_gate,1+via_up+via_gate,b.norm(dim=1),D],-1)


def acquire(w,hosts,block):
    """B only. Requires pinned clean block and approved 128 x 64 hosts.
    Retain arbitrary-channel first-position trajectories for matched comparisons.
    """
    require(hosts,*w.values())
    if hosts.shape!=(128,64) or len(w)!=99:
        raise ValueError("panel")
    x=w['wte.weight'][hosts]
    parts=[x[:,0].double()]
    levels=[]
    focal={}
    for i in range(16):
        old=x
        x,z,h,q,k,up,gate=block(w,i,x,record=True)
        parts.extend([h[:,0].double()-old[:,0].double(),x[:,0].double()-h[:,0].double()])
        d=x.abs().flatten(1).median(1).values
        a=x[:,0]
        rare=(x.abs()>100*d[:,None,None]).any(-1).sum(1)<=3
        levels.append((a,d,x.abs().argmax(1)==0,rare))
        if i in (5,15):
            u=1319 if i==5 else 1367
            D=w[f'blocks.{i}.ff_out.weight'][:,u].double()
            focal['unit'+str(i)]=z[:,0,u,None].double()*D
            focal['factors'+str(i)]=t.stack([up[:,:,u],gate[:,:,u],z[:,:,u]],-1)
            ug=t.stack([r[u] for r in w[f'blocks.{i}.ff_proj.weight'].chunk(2)])
            gamma=w[f'blocks.{i}.ff_norm.weight']
            trio=t.zeros_like(D,dtype=t.bool)
            trio[[315,343,270]]=True
            focal['slope'+str(i)]=t.stack(
                [slopes(h[:,0],gamma,ug,D,m) for m in (trio,~trio,trio|~trio)])
    P=t.stack(parts,1)
    if not t.allclose(P.sum(1),x[:,0].double(),rtol=1e-6,atol=1e-6):
        raise ValueError("additivity failed")
    A,S,peak,rare=[t.stack(col,1) for col in zip(*levels)]
    return dict(start=A,scale=S[...,None],peak=peak,rare=rare,parts=P,**focal)
