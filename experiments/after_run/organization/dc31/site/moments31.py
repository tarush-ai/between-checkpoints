from field31 import *
from dose17 import construct,kernel
NAME='transformer.blocks.5.ff_out.weight'
def run(B):
    tr=B.tr;k=B.k
    pilot=B.item['pilot']
    p=B.params[NAME];j=choice(B)
    valid(5,j)
    mask=t.zeros_like(p,dtype=t.bool)
    xy=bank(311440);fit=bank(310020)
    assert len(t.unique(t.cat([fit[0],xy[0]]),dim=0))==256
    def sub(a):return a.detach()[:,j].contiguous().clone()
    def state():return tr.optim.state[p]
    records={};refs={};curves={};edits={};cases={};costs={};mov={};met={};rival={};tails={}
    grid=[1,2,5,10,15,20]
    before=sub(p)
    def observe(i):
        if i==1:
            records['entry']=memory.snapshot(tr)
            records['base1']=[sub(u) for u in (p,state()['exp_avg'],state()['exp_avg_sq'])]
            records['native']=(sub(p).double()-before).norm()*2
            w=model(tr)
            records['read']=reader(w,xy,j)
            records['up']=nn.normalize(reader(w,fit,j).mean(0).flatten(),dim=0).view(384,-1)
        if i==2:
            records['base2']={n:q.detach().clone() for n,q in B.params.items()}
        if i in grid:
            a,z,u,v=panel(B,xy,j);refs[i]=(a,z,u,v)
    B.anchor(observe)
    goal=records['up']
    gen0=gen(312874+k)
    random=goal.flatten()[t.randperm(goal.numel(),generator=gen0,device=D)].view_as(goal)
    def before_step(name,i):
        st=state()
        values=[sub(u) for u in (p,st['exp_avg'],st['exp_avg_sq'],p.grad)]
        cfg=group(tr,p)
        if i==1:
            if name=='sham':
                chosen,m,v,trial=construct(cfg,values,k)
                assert int(chosen.sum())>=1000
                assert all(restore.bits(a,b) for a,b in zip(trial,records['base1']))
                mask[:,j]=chosen
                records.update(chosen=chosen,m=m,v=v,info=cfg)
                # Interval control. Compare signs reconstructed with the squared-length rule.
                aa,bb=values[1].double()*cfg['betas'][0],values[3].double()*(1-cfg['betas'][0])
                exact=(aa*bb).sum(0)
                recovered=(trial[1].double().square()-aa.square()-bb.square()).sum(0)/2
                tol=1.e-5*(aa.square()+bb.square()).sum(0)
                ok=recovered.abs()>tol
                met.update(alignment=t.stack([ok.sum(),((exact.sign()==recovered.sign())&ok).sum(),((exact<0)&ok).sum()]))
                st['exp_avg'][:,j]=values[1];st['exp_avg_sq'][:,j]=values[2]
            elif name in ('one','five','alternate','repeat','wipe'):
                st['exp_avg'][:,j]=records['m'];st['exp_avg_sq'][:,j]=records['v']
        elif i==2:
            if name in ('sham','alternate','five','repeat','wipe'):
                pred=memory.forecast(*values,k+1,cfg)['delta']
                expected=kernel(*values,k+1,cfg)
                if name=='sham':
                    records.update(pred=pred,kernel=expected[0],grad=values[3])
                elif name in ('alternate','five','repeat'):
                    d=pred-records['pred']
                    scrambled=d.flatten()[at(d.numel(),311180+k)].view_as(d)
                    def push(r):return -(records['read']*r).sum(1)
                    rival.update(projection=push(d),shuffle=push(scrambled),d=d,exact=expected[0])
                    assert restore.bits(values[3],records['grad'])
                    print('PREDICTED',name,digest(rival['projection']),digest(rival['shuffle']),flush=True)
    def check2(name):
        u=records['base2'];reference=u[NAME]
        assert all(restore.bits(q,u[n]) for n,q in B.params.items() if n!=NAME)
        assert restore.bits(p[~mask],reference[~mask])
        z=sub(p)
        assert restore.bits(z,rival['exact'])
        diff=z.double()-sub(reference)
        residual=(diff-rival['d']).abs().max()
        assert diff.norm()>0 and residual<1.e-6
        signal=(diff*records['grad'].double()).sum()
        stamp=digest(p.detach())
        if 'stamp' in met:assert met['stamp']==stamp
        met.update(stamp=stamp,n=(diff!=0).sum(),dose=diff.norm(),max_error=residual,dot=signal,
           prediction_cos=nn.cosine_similarity(diff.flatten(),rival['d'].flatten(),dim=0),strict=(diff.norm()>.001)&(signal>0))
        if 'second' in records:assert h.ref.state(tr)==records['second']
        records['second']=h.ref.state(tr)
    def execute(name,n):
        B.reset(name,n)
        move=T(0.);hist=[];finite=[];degrees=[]
        for i in range(1,n+1):
            untouched=name in ('sham','wipe') or (name=='delay' and i<=5)
            special=name in ('alternate','one','five','repeat','wipe')
            B.step(i,before=(lambda:before_step(name,i)) if i<=2 and (special or name=='sham') else None,
                match=untouched and not (name=='wipe' and i==1),trace=(i==1 or (special and i==2)))
            with t.no_grad():
                if i==1:
                    if special:
                        post=memory.snapshot(tr)
                        memory.exact(records['entry'],post,NAME,mask)
                        del post
                        if name=='wipe':
                            state()['exp_avg'][:,j]=records['base1'][1];state()['exp_avg_sq'][:,j]=records['base1'][2]
                            assert h.ref.state(tr)==B.states[1]
                        else:
                            moment=h.ref.state(tr)
                            if 'moment' in met:assert moment==met['moment']
                            assert moment!=B.states[1];met['moment']=moment
                    else:assert h.ref.state(tr)==B.states[i]
                if i==2:
                    if special and name!='wipe':check2(name)
                    if name=='sham':assert restore.bits(sub(p),records['kernel'])
                if (i==1 and name in ('native','fixed','opposite','random','ulp','randomulp')) or (name=='delay' and i==6):
                    pre=sub(p)
                    assert h.ref.state(tr)==B.states[i]
                    vec=random if name in ('random','randomulp') else (-goal if name=='opposite' else goal)
                    if name in ('ulp','randomulp'):delta=vec.sign()*2**-15
                    else:delta=vec*(records['native'] if name=='native' else .05)
                    p[:,j]=(pre.double()+delta).float()
                    move=(sub(p).double()-pre).norm()
                    assert (move/delta.norm()-1).abs()<1.e-5
                    tails[name]=dict(when=i,vector=digest(delta),cos=nn.cosine_similarity(delta.flatten(),goal.flatten(),dim=0))
                if i in grid:
                    ma,baseline,u,old=refs[i]
                    a,_,est,level=panel(B,xy,j,baseline,finite=name in ('five','alternate','ulp','randomulp','sham'))
                    if untouched or (special and i==1):
                        assert t.equal(a[:,:2],ma[:,:2]) and t.equal(a[:,3:],ma[:,3:]) and t.equal(level,old)
                        if est is not None:assert t.equal(est,u)
                    hist.append(a);degrees.append(level-old)
                    if est is not None:finite.append(est)
            tick()
        B.end()
        curves[name]=t.stack(hist);cases[name]=t.stack(degrees)
        if finite:edits[name]=t.stack(finite)
        mov[name]=move
    # Clean history is the untouched anchor. Recreate its full horizon with an identity assignment first.
    execute('sham',5 if pilot else 20)
    execute('wipe',2)
    if pilot:execute('one',1)
    main='five' if pilot else 'alternate'
    execute(main,5 if pilot else 20)
    execute('repeat',2)
    if not pilot:
        order=['fixed','native','ulp','opposite','random','delay','randomulp']
        for b in at(len(order),313320+k).tolist():execute(order[b],20)
    truth=edits[main][1]-refs[2][2]
    result=forecast(rival['projection'],rival['shuffle'],truth,refs[1][2])
    clock=t.stack([refs[i][0] for i in grid])
    line=clock[0,:,0]+(T(grid)[:,None]-1)/19*(clock[-1,:,0]-clock[0,:,0])
    signal=(clock[:, :,0]-line).abs().mean(0)
    priv=dict(contrib=edits,paired=cases,pred=t.stack([rival['projection'],rival['shuffle'],truth,refs[1][2]]))
    return dict(study='moments',pilot=pilot,ids=j,clock=clock,visits=grid,curves=curves,movement=mov,edit=tails,
       selected=mask.sum(),parity=met,forecast=result,info=signal,optimizer=records['info'],passed=True),priv
