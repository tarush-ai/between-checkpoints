"""Matched perturbations, recomputed later attention and one split-panel extension."""
arms="noop restore zero mean donor opposite orth tiny plus clamp minus clampM same sameBoth anti antiBoth control controlBoth".split()
additional="wide fixed reflected reflectedFixed swapA swapAClamp swapB swapBClamp".split()

def treatment(w,b,h,z,y,final,sel,idx):
    units=sel['unit'][idx]
    j=units.repeat_interleave(8)
    r,q=sel['r'][idx].flatten(),sel['q'][idx].flatten()
    x=h[r,q].double()
    scalar0=z[r,q,j].double()
    base=y[r,q].double()
    u,g,d=rows(w,b,j)
    train=reps[fold<3]
    tp=t.where(q==0,0,q)
    bank=h[train[:,None],tp].double()
    values=z[train[:,None],tp,j].double()
    donor=norm(bank-x).argmin(0)
    k=ar(len(j))
    axis0=unit(d)
    sd=dot(bank,axis0).std(0)
    assert (sd>0).all()
    tangent=unit(t.roll(axis0,7,-1)-scale(axis0,dot(t.roll(axis0,7,-1),axis0)))
    shift=scale(d,scalar0)
    small=values.std(0).clamp_min(1e-9)/32
    # Restoring the cached state must restore the clean path.
    edit=[base,base.clone(),base-shift,base+scale(d,values.mean(0)-scalar0),
          base+scale(d,values[donor,k]-scalar0),base-2*shift,
          base+scale(tangent,norm(shift)),base+scale(d,small)]
    grad=[]
    for sign in (1,-1):
        xp=x+scale(axis0,sign*sd/32)
        free,products=mlp(w,b,xp.float())
        delta=products[k,j].double()-scalar0
        edit.extend([free.double(),free.double()-scale(d,delta)])
        grad.append(paired(xp,w,b,j))
    finite=(grad[0]-grad[1])*norm(d)*16/sd
    peer=sel['peers'][idx].repeat_interleave(8,0)
    part=z[r[:,None,None],q[:,None,None],peer].double()
    writer=w[keys(b)[1]].T[peer].double()
    collective=scale(writer,part).sum(2)
    for c in collective.unbind(1):edit.extend([base-c,base-c-shift])
    effect=[]
    def run(changes):
        for lo in range(0,len(changes),3):
            a=t.stack(changes[lo:lo+3]).float()
            v=y[r].expand(len(a),-1,-1,-1).clone()
            v[:,k,q]=a
            full=tail(w,b,v.flatten(0,1)).view_as(v)
            prior=ar(64)[None,:]<q[:,None]
            # Same batch shape avoids interpreting a kernel scheduling difference as a causal edge.
            if lo==0 and not effect:
                assert t.equal(full[0],full[1])
                assert (full[0]-final[r]).abs().max()<.02
            if prior.any():assert t.equal(full[:,prior],full[:1,prior].expand_as(full[:,prior]))
            effect.append(score(w,final[r],full,r,q))
    run(edit)
    # Equal-length radial reflection about projection of the clean incoming state.
    xp=x+scale(axis0,sd/2)
    e=unit(xp)
    r2=2*dot(x,e)-norm(xp)
    xr=scale(e,r2)
    yp,p=mlp(w,b,xp.float())
    yr,a=mlp(w,b,xr.float())
    yp,yr=yp.double(),yr.double()
    ph=scale(d,p[k,j].double()-scalar0)
    ah=scale(d,a[k,j].double()-scalar0)
    valid=(r2>0)&(norm(xr-xp)>1e-5*norm(x))&((norm(xp-x)-norm(xr-x)).abs()<1e-7*norm(x))
    for e0 in [xp,xr]:
        for r0 in [u,g]:
            ref=dot(rms(bank),r0)
            val=dot(rms(e0),r0)
            valid&=(val>=ref.amin(0))&(val<=ref.amax(0))
    run([yp,yp-ph,yr,yr-ah,yp+xr-xp,yp+xr-xp-ph,yr+xp-xr,yr+xp-xr-ah])
    out=t.cat(effect)
    assert out.shape==(26,len(j),2,5)
    gap=out[0,:,0,0].abs()
    assert gap.max()<.003 and (out[0,:,0,3]<.0003).all()
    # Independent full-sequence rerun for one deletion. Compare at the edited and next predictor.
    x0=w['wte.weight'][hosts[r[:1]]]
    for ib in range(16):
        x0=block(w,ib,x0)
        if ib==b:x0[0,q[0]]=edit[2][0].float()
    alt=readout(w,x0[0,q[0]])
    agree=(alt-readout(w,tail(w,b,t.cat([y[r[:1],:int(q[0])],edit[2][0].float()[None,None],y[r[:1],int(q[0])+1:]],1))[0,q[0]])).abs().max()
    assert agree<.003
    return dict(effects=out.permute(1,0,2,3).reshape(len(units),8,26,2,5).float(),
        local=join2(finite,scalar0.abs()/rms0(values).clamp_min(1e-14),valid.double(),gap,
            norm(shift),small,sd,scalar0,values.mean(0),values[donor,k]).view(len(units),8,-1).float())

def summary(measure,local):
    change=measure[:,:,:,0,0].double()
    loss=change-change[:,:,0,None]
    floor=t.maximum(5*local[:,:,3],T(.001))
    silence=(local[:,:,1]<.01)&(loss[:,:,2].abs()<floor)&(loss[:,:,7].abs()<floor)
    supported=silence&(loss[:,:,3]>floor)&(loss[:,:,4]>floor)
    radial=local[:,:,2]>0
    before=loss[:,:,19]-loss[:,:,18]
    after=loss[:,:,23]-loss[:,:,22]
    interaction=loss[:,:,[13,15,17]]-loss[:,:,[12,14,16]]-loss[:,:,2,None]
    return dict(n=loss.numel()//len(loss[0,0]),zero=dist(loss[:,:,2]),quiet=silence.sum(),
        force=(silence&(loss[:,:,3]>floor)).sum(),donor=supported.sum(),radial=radial.sum(),
        flips=(radial&(before*after<0)&(before.abs()>floor)&(after.abs()>floor)).sum(),
        peer=interaction.abs().mean((0,1)),later=dist(measure[:,:,2,1,0]),noOp=local[:,:,3].max(),
        own=(loss[:,:,2].abs()>floor).sum(),harm=(loss[:,:,2]>floor).sum())

def main():
    f=frame()
    for quarter,k in enumerate(dates):
        w=model(matrices(k))
        d=loadpart('census'+str(k))
        assert t.equal(d['address'],ids)
        final=tail(w,-1,w['wte.weight'][hosts])
        packet={}
        effects=[]
        local=[]
        rows0=[]
        report=[]
        bios=[]
        checks=[]
        groups=[]
        for b,h,z,y in layers(w):
            stepcheck()
            assert t.equal(mlp(w,b,h)[0],y)
            if req['mode']=='pilot':
                if b in (1,2,5):bios.append(biography(w,b,h,z,y,final,f,k))
                checks.append(forecast_check(w,b,h,z,d))
                if b in (1,2,5,15):groups.append(coalition(w,b,h,d))
            p=selection(w,b,h,z,f,d,k,quarter)
            packet['Nh'+str(b)]=p.pop('Nh')
            packet['nh'+str(b)]=p.pop('nh')
            p.pop('eligible')
            n=len(p['unit'])
            if not n:
                report.append(dict(b=b,n=0))
                continue
            batches=[treatment(w,b,h,z,y,final,p,slice(i,i+8)) for i in range(0,n,8)]
            e,l=[t.cat([x[m] for x in batches]) for m in ['effects','local']]
            assert t.isfinite(e[:,:,:,0]).all()
            p['physical']=b*1536+p['unit']
            rows0.append(p)
            effects.append(e)
            local.append(l)
            report.append(dict(b=b,**summary(e,l)))
        if effects:
            e,l=t.cat(effects),t.cat(local)
            packet.update({n:t.cat([v[n] for v in rows0]) for n in rows0[0]},effects=e,local=l)
            info=summary(e,l)
            info.update(top=packet['physical'][e[:,:,2,0,0].abs().amax(1).topk(min(8,len(e))).indices],
                         arms=arms+additional,screenMiss=packet['miss'].sum(),tokenLayers=len(e)*8*26*64)
        else:info=dict(n=0)
        publish("causal"+str(k),packet,dict(W=k,wave=req['mode'],byBlock=report,biographies=bios,forecasts=checks,groups=groups,**info))

