# Rank all visible units by the first host fold. Track sign and replication independently.
M=len(ids)
layers=ids//1536
roster=t.stack([t.nn.functional.pad(t.where(layers==i)[0],(0,1536-int(eligible[i].sum())),value=M) for i in range(16)])
def select(x):
    first=x[:,0:12:2]
    second=x[:,1:12:2]
    good=x[:,12:18]>0
    scores=t.nn.functional.pad(first.abs(),(0,1),value=-1)[:,:,roster]
    idx=scores.argsort(dim=-1,descending=True,stable=True)[...,:33]
    u=roster.expand(len(x),6,-1,-1).gather(-1,idx).flatten(2)
    a=first.gather(2,u)
    b=second.gather(2,u)
    return u,a,b,good.gather(2,u)
def analyze(u,a,b,good,width,reverse=False):
    # Each unit occurs once per task per time. Lexicographic sort gives contiguous histories.
    def slice0(x):return x.view(len(vis),16,33)[:,:,:width].flatten(1)
    q=slice0(u);f=slice0(a);s=slice0(b);v=slice0(good)
    endpoint=t.zeros((3,M),device=dev,dtype=F)
    endpoint[0,q[-1]]=1
    endpoint[1,q[-1]]=f[-1].sign().double()
    endpoint[2,q[-1]]=v[-1].double()
    date=T(vis,I)[:,None].expand_as(q)
    ii,jj=t.where(v)
    ix=q[ii,jj]
    time=date[ii,jj]
    sign=f[ii,jj].sign()
    y=s[ii,jj]*sign
    order=(ix*N+time).argsort()
    ix,time,sign,y=[z[order] for z in (ix,time,sign,y)]
    if not len(ix):return dict(n=0),None
    run=(ix[1:]!=ix[:-1])|(time.diff()!=1)|(sign.diff()!=0)
    st=t.cat([ar(1),t.where(run)[0]+1])
    end=t.cat([st[1:],T([len(ix)],I)])-1
    d=end-st+1
    starts=time[st];ends=time[end];addr=ix[st];pol=sign[st]
    missing=endpoint[0,addr]==0
    wrong=endpoint[1,addr]!=pol
    unknown=(starts==0)|~ok[(starts-1).clamp_min(0)]|(ends==N-1)|~ok[(ends+1).clamp_max(N-1)]
    energy=t.nn.functional.pad(y.double().cumsum(0),(1,0))
    mass=energy[end+1]-energy[st]
    def score(sel):
        return dict(n=sel.sum(),units=addr[sel].unique().numel(),omitted=(missing&sel).sum(),wrong_or_missing=(wrong&sel).sum(),
            gated_omitted=((endpoint[2,addr]==0)&sel).sum(),mass=mass[sel].sum(),omitted_mass=mass[missing&sel].sum(),
            censored=(unknown&sel).sum(),days=d[sel].sum(),missed_days=d[missing&sel].sum())
    keep=d>=3
    out=dict(duration=[score(d>=i) for i in (1,3,5,20)],interior=score(keep&~unknown),by_stage=[
        score(keep&(starts>=l)&(starts<h)) for l,h in regions()[1:]],by_layer=[score(keep&(layers[addr]==i)) for i in range(16)],
        support=dist(d),qualifying=v.sum(),selected=q.numel(),terminal_verified=v[-1].sum(),
        union=q.unique().numel(),terminal_n=16*width,
        near_tie=((a.view(-1,16,33)[:,:,width-1].abs()-a.view(-1,16,33)[:,:,width].abs())<=1e-7).sum())
    if width==16:
        # Visibility ceiling for exact episodes even if a single sample would suffice for detection.
        out['cadence']={}
        for stride in (2,5,10,20,40,120,240):
            touched=((starts+stride-1)//stride*stride<=ends)|(ends==N-1)
            out['cadence'][stride]=dict(unseen=score(keep&~touched),
                interior_unseen=score(keep&~touched&~unknown),
                phase_mean_loss=(1-(d[keep].double()/stride).clamp_max(1)).mean())
        # Same budget as the terminal roster. A period-matched oracle is an upper bound.
        other={}
        for tag,when in [('first',0),('middle',len(q)//2),('last',-1)]:
            roster0=t.zeros(M,device=dev,dtype=t.bool)
            roster0[q[when]]=True
            other[tag]=dict(k=vis[when],missed=(keep&~roster0[addr]).sum())
        # Retrospective upper bound for any fixed per-layer roster of 16.
        freq=t.bincount(addr[keep],minlength=M)
        best=t.stack([freq[layers==i].topk(16).values.sum() for i in range(16)]).sum()
        other['oracle_missed']=keep.sum()-best
        other['expected_random_missed']=(1-16/eligible.sum(1)[layers[addr[keep]]].double()).sum()
        out['rosters']=other
        out['admitted']=dict(n=keep.sum(),mean_train=f[v].abs().mean(),mean_test=s[v].abs().mean(),
            agreed=(f*s>0).double().mean(),raw_test=(s*f.sign()).mean())
    # One row per observed positive or negative screen episode. Endpoints are observed bounds only.
    record=t.stack([ids[addr],starts,ends,pol.long(),missing.long(),unknown.long()],1).int()
    return out,record
def main():
    assert vis[-1]==N-1
    # Save sparse top ranks once in device memory.
    parts=[]
    for i in range(0,len(vis),128):
        x=tile_read(i)
        u,a,b,v=select(x)
        parts.append(t.stack([u.float(),a,b,v.float()]))
        if i%4096==0:tick('rank '+str(i))
    results=[]
    for j in range(6):
        z=t.cat([p[:,:,j] for p in parts],1)
        out={}
        for width in (8,16,32):
            stats,record=analyze(z[0].long(),z[1],z[2],z[3].bool(),width)
            out[width]=stats
            if width==16 and record is not None:
                tile_write('runs'+str(j),record)
                # Per-unit summaries, including those with zero observed episodes.
                u,s,e,sign,miss,gap=record.long().T
                duration=e-s+1
                dated=t.zeros((N,5),device=dev,dtype=I)
                long=duration>=3
                for lane,event in enumerate([long,long&miss.bool(),long&gap.bool(),duration<3]):
                    dated[:,lane]=t.bincount(s[event],minlength=N)
                dated[:,4]=t.bincount(e[long],minlength=N)
                binary('events'+str(j),dated.masked_fill(~ok[:,None],-1))
                # Two compact words per primary run. Preserve all runs privately.
                code=t.stack([u[long]*4+2*miss[long]+(sign[long]>0),s[long]*32768+e[long]],1).int()
                blob=zlib.compress(code.contiguous().cpu().numpy().tobytes(),1)
                if len(blob)<14000000:put('public-ranges'+str(j)+'.z',blob)
                def counts(m):
                    return t.bincount(u[m],minlength=U)[ids]
                use=duration>=3
                binary('bio'+str(j),t.stack([counts(use),counts(use&(sign>0)),counts(use&miss.bool()),counts(use&gap.bool()),
                    counts(~use),t.bincount(u[use],weights=duration[use].double(),minlength=U)[ids]]))
        results.append(out)
        tick('episodes '+str(j))
    save('episodes',dict(results=results,thresholds=[1,3,5,20]))
main()
