"""Separate signed location, absolute write scale, local orientation and label utility."""
def loss_terms(w,b,y,h,idx,r,q,params):
    # Intervention changes only one focal write, then evaluates the full model suffix.
    gain=w[keys(b)[2]].double()
    x=rms(h[r,q].double())*gain
    def vector(m):
        u,g,d=m.unbind(-2)
        return scale(d,dot(u,x)*nn.silu(dot(g,x)))
    clean=t.stack(rows(w,b,idx),1)
    original=scale(clean[:,2],paired(h[r,q].double(),w,b,idx))
    old=y[r].clone()
    result=[]
    for subset in params.split(3):
        delta=vector(subset)-original
        alt=old.expand(len(subset),-1,-1,-1).clone()
        alt[:,ar(len(r)),q]+=delta.float()
        v=tail(w,b,alt.flatten(0,1)).view_as(alt)
        z=v[:,ar(len(r)),q]
        result.append(at(w,z,hosts[r,q+1][None].expand(len(v),-1))[0])
    return t.cat(result)

def change(w,b,h,j,a):
    s=h[reps,0].double()
    u,g,d=a.unbind(1)
    l=w[keys(b)[2]].double()
    L=tile(t,s,u*l,g*l,d,j,allowed,b)
    v=L['base']*norm(d)
    return join2(v.mean(0),v.mean(0).abs(),v.std(0),L['det'].mean(0),L['det'].amin(0))

def diagnostics(a):
    before,observed,carry,start,later,full,sp,lp,tot,cf,sf,lf,ff,spf,lpf,tf=a.unbind(0)
    first=start-carry
    second=full-later
    later1=later-carry
    later2=full-start
    x=(first+second)/2
    y=(later1+later2)/2
    fx=(sf-cf+ff-lf)/2
    fy=(lf-cf+ff-sf)/2
    err=t.stack([sp-start,lp-later,full-tot,observed-full,spf-sf,lpf-lf,ff-tf]).abs().amax(0)
    return t.stack([observed-before,carry-before,full-carry,x,y,fx,fy,first,second,later1,later2,second-first,err],-1)

def credit(k,root,new,obs,moments):
    old=model(root)
    arms=adam(k,root,old,new,obs,moments)
    names=list(arms)
    assert names[:3]==['before','observed','adaptivecarry'] and len(names)==16
    f=frame()
    full=[]
    sample=[]
    reports=[]
    src=obs['sources'].flatten(2).norm(dim=2).T
    for (b,h,n,y),(b1,h1,n1,y1) in zip(layers(old),layers(new)):
        assert b==b1
        stepcheck()
        j=members[b]
        loc=t.searchsorted(ids,j+b*1536)
        changed=t.stack([change(old,b,h,j,v[loc]) for v in arms.values()])
        current=diagnostics(changed)
        incoming=change(old,b,h1,j,arms['before'][loc])
        context=change(new,b,h1,j,arms['before'][loc])
        finished=change(new,b,h1,j,arms['observed'][loc])
        swaps=t.stack([incoming-changed[0],context-incoming,finished-context,finished-changed[0]],-1)
        # Equal-unit projected change of signed write onto readout adjoints on the pre-step panel.
        with t.enable_grad():
            seed=y.detach().requires_grad_()
            end=tail(old,b,seed)
            objective=at(old,end[reps,0],hosts[reps,1])[0].sum()
            direction=t.autograd.grad(objective,seed)[0][reps,0].double()
        def proj(v):
            u,g,d=v[loc].unbind(1)
            x=rms(h[reps,0].double())*old[keys(b)[2]]
            return ((x@u.T)*nn.silu(x@g.T)*(direction@d.T)).mean(0)
        projected=diagnostics(t.stack([proj(v) for v in arms.values()]))
        # Eight probability addresses plus 4 quiet, 4 high forecast errors and 4 ordinary controls.
        use=f['random'][b,:8]
        used=t.isin(j,use)
        pool=ar(len(j))
        select=[use]
        for score0 in [-changed[0,:,2],(projected[:,2]-projected[:,0]).abs(),-abs(ranks(changed[0,:,1])-.5)]:
            a=score0.masked_fill(used,-t.inf).topk(4).indices
            select.append(j[a])
            used[a]=True
        chosen=t.cat(select)
        take=t.searchsorted(ids,chosen+1536*b)
        key=chosen.repeat_interleave(8)
        sl=take.repeat_interleave(8)
        r,q=[f[a][b*24:b*24+len(chosen)].flatten() for a in ['r','q']]
        anchor=t.stack([v[sl] for v in arms.values()])
        a=loss_terms(old,b,y,h,key,r,q,anchor)
        lp=loss_terms(new,b,y1,h1,key,r,q,anchor[:2])
        effects=diagnostics(a)
        last=lp[1]-lp[0]
        observed=effects[:,0]
        delta=effects[:,2]
        # No-op against an independent native path. A failed precision gate is never a correct sign.
        ref=tail(old,b,y[r])
        base=at(old,ref[ar(len(r)),q],hosts[r,q+1])[0]
        noop=(a[0]-base).abs()
        assert noop.max()<.003
        floor=t.maximum(T(.001),5*(effects[:,-1]+noop))
        support=obs['support'][sl]
        floor=floor.masked_fill(~support,t.inf)
        normgap=src[sl,0]-src[sl,1]
        functional=effects[:,3].abs()-effects[:,4].abs()
        fixed=effects[:,5].abs()-effects[:,6].abs()
        size=(src[sl].sum(1)*.01+norm(obs['remainder'][sl].flatten(1)))
        outlook=t.stack([solve_sign(delta,observed,floor,floor),solve_sign(observed,last,floor,floor),
                solve_sign(normgap,functional,size,floor),solve_sign(normgap,fixed,size,floor)],1)
        example=join2(observed,delta,last,normgap,functional,floor)
        sample.append(dict(physical=chosen+1536*b,loss=effects.view(-1,8,13).float(),last=last.view(-1,8).float(),
            cells=outlook.view(-1,8,4).byte(),floor=floor.view(-1,8).float(),noop=noop.view(-1,8).float(),r=r.view(-1,8),q=q.view(-1,8)))
        a0=current[:,0]
        net=swaps[:,0,3]
        guard=t.maximum(a0[:,-1]*5,.01*rms0(a0[:,0]))
        c=solve_sign(a0[:,0],net,guard,guard)
        counter=solve_sign(current[:,:,0],swaps[:,:,3],t.maximum(current[:,:,-1]*5,.01*rms0(current[:,:,0])),
                t.maximum(current[:,:,-1]*5,.01*rms0(current[:,:,0])))
        both=obs['support'][loc]
        norm0=src[loc,0]-src[loc,1]
        rank0=current[:,:,3].abs()-current[:,:,4].abs()
        rank=solve_sign(norm0[:,None],rank0,(.01*src[loc].sum(1)+norm(obs['remainder'][loc].flatten(1)))[:,None],
            t.maximum(.01*rms0(current[:,:,2]),5*current[:,:,-1])).masked_fill(~both[:,None],4)
        error0=(outlook==1)|(outlook==2)
        importance=join2(observed.abs(),last.abs(),functional.abs(),fixed.abs())
        picks=(importance*error0).argmax(0)
        record=join2(key[picks],picks//8,picks%8,r[picks],q[picks],observed[picks],delta[picks],
                last[picks],effects[picks,3],effects[picks,4],normgap[picks],floor[picks],error0[picks,ar(4)].double())
        reports.append(dict(b=b,exceptions=record,orientation=response_test(old,new,b,h,h1,j),n=len(j),valid=both.sum(),write=status_report(c),rank=status_report(rank),
            counters=status_report(counter),random=status_report(outlook[:64]),selected=status_report(outlook[64:]),
            noOp=noop.max(),norms=quant(src[loc]),use=quant(obs['norms'][loc]),inherited=quant(swaps[:,0]),
            projected=quant(projected[:,0]),examples=example[observed.abs().topk(2).indices]))
        full.append(dict(changes=current[:,[0,3]][:,:,[0,1,2,3,4,5,6,12]].float(),swaps=swaps[:,[0,3]].float(),
            rank=rank.byte(),counter=counter.byte(),projected=projected[:,[0,1,2,3,4,12]].float()))
    d={k0:t.cat([item[k0] for item in sample]) for k0 in sample[0]}
    table={k0:t.cat([item[k0] for item in full]) for k0 in full[0]}
    rand=d['cells'].view(16,20,8,4)[:,:8].reshape(-1,4)
    assert t.equal(ids,eligible.nonzero().flatten())
    publish('credit'+str(k),dict(**table,**d,src=src.float(),use=obs['norms'].float(),support=obs['support'],address=ids.int()),
            dict(W=k,eligible=len(ids),supported=obs['support'].sum(),byBlock=reports,lr=obs['lr'],active=obs['counts'],
                random=status_report(rand),counter=status_report(table['counter']),rank=status_report(table['rank']),
                rounding=dist(obs['error']),adam=obs['adamError'].max(),norms=quant(src),clip=obs['clip']))

