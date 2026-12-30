from common11 import *
def original(k):
    sys.path.insert(0,str(Path.cwd()))
    import check02 as ck
    sys.path.pop(0)
    ids=t.frombuffer(bytearray(h.raw('ids'+str(k))),dtype=t.int16).cuda().reshape(96,2048).long()&65535
    g=obs(k)
    m=g('M').bool()
    assert ids.max()<50280 and t.equal(m,m[:,:1]&(ar(2048)<2047))
    ck.check(k,dict(input=ck.digest(ids),mask=ck.digest(m[:,0])),h.doc('record'+str(k)))
    valid=m[:,0]
    slots=g('slots')[:,0]
    pos=(slots[:,2]&4095)-1
    ix=ar(96)[valid]
    assert t.equal(ids[ix,pos[ix]],slots[ix,3]&0xffffffff) and t.equal(ids[ix,pos[ix]+1],slots[ix,3]>>32)
    assert (g('CE')[~m[:,:2047]]==0).all()
    return ids,g,valid,pos
def run(item):
    raw=prior('blind');dates=raw['k'].tolist()
    assert dates==item['batches']
    valid=raw['adjust'][:,:,0].bool();dev=raw['dev'];cluster=raw['label']
    ids0=[];mass=[];tables=[];features=[];stats=[]
    legal=visible().flatten().nonzero().flatten()
    rowptr=(ar(16)*1470+(ar(16)>8).long())[:,None]+ar(1470)
    for i,k in enumerate(dates):
        ids,g,m,pos=original(k)
        assert t.equal(valid[i],m)
        E=g('E').flatten(1)[:,legal]
        F0=g('F').flatten(1)[:,legal].nan_to_num()
        ce=g('CE').double().sum(1)/2047
        check=(ce[m]-raw['adjust'][i,m,2]).abs().max()
        assert check<1e-5
        arg=(g('arg').flatten(1)[:,legal].long()&131071)//2048+48*ar(2)[:,None]
        occ=t.stack([t.bincount(arg[:,row].flatten(),minlength=96) for row in rowptr],-1).float()
        q=t.stack([E[:,rowptr].sum(2),E[:,rowptr].abs().sum(2),occ,F0[:,rowptr].abs().mean(2),F0[:,rowptr].mean(2)],1)
        q=q/q.abs().sum(-1,True).clamp_min(1e-35)
        assert (q[m]-raw['features'][i,m]).abs().max()<1e-5
        row=E.abs();mass.append(row/row.sum(1,True).clamp_min(1e-20))
        unigram=t.bincount(ids[m].flatten(),minlength=50280).double()
        surprisal=-(unigram[ids].clamp_min(1)/unigram.sum()).log().mean(1)
        stats.append(t.stack([ce,surprisal,g('M').double().sum(1)],1))
        ids0.append(ids)
        tables.append(dict(step=k,valid=m.sum(),mean_CE=ce[m].mean(),median_position=pos[m].median(),
            decoder_error=check,extreme=occ.sum(),mean_F=F0[m].abs().mean(),mean_E=row[m].mean()))
    ids=t.stack(ids0)
    mass=t.stack(mass).double()
    stats=t.stack(stats)
    train=valid&dev[:,None]
    x=(stats-stats[train].mean(0))/stats[train].std(0).clamp_min(1e-6)
    design=t.cat([t.ones_like(x[:,:,:1]),x,x.square(),x[:,:,0:1]*x[:,:,1:2]],2)
    h0=design[train];coef=t.linalg.solve(h0.T@h0+t.eye(h0.size(1),device=D,dtype=F),h0.T@cluster[train].double())
    fitted=(design@coef).masked_fill(~valid,-t.inf)
    order=fitted.argsort(dim=1,descending=True,stable=True).argsort(1)
    base=order<cluster.sum(1,True)
    mask=(t.cdist(x,x)).masked_fill((~valid|cluster)[:,None,:],t.inf)
    near=mask.argmin(-1)
    lags=ar(57)+8
    repeat=[];cont=[]
    for lag in range(8,65):
        equal=(ids[:,:,:-lag]==ids[:,:,lag:])
        shared=equal[:,:,:-1].unfold(-1,4,1).all(3)
        repeat.append(shared.double().mean(-1))
        cont.append((shared&equal[:,:,4:]).double().mean(-1))
    hit=t.stack(repeat,-1);next0=t.stack(cont,-1)
    def diff(m):
        n=m.sum(1)
        def one(stat):
            matches=stat[ar(36)[:,None],near]
            return t.stack([(stat*m[:,:,None]).sum(1),(matches*m[:,:,None]).sum(1)],1)/n.clamp_min(1)[:,None,None]
        return one(hit),one(next0)
    freq,follow=diff(cluster)
    def select(lab):
        a=lab&train;b=train&~lab
        early=mass[a].mean(0);rest=mass[b].mean(0)
        scale=mass[train].std(0).clamp_min(1e-20)
        score=(early-rest)/scale
        winners=t.stack([score.masked_fill(legal//1536!=l,-t.inf).argmax() for l in range(16)])
        diff=hit[a].mean(0)-hit[b].mean(0)
        eligible=(lags%4==0)&(lags>=12)&(lags<=32)
        best=lags[diff.masked_fill(~eligible,-t.inf).argmax()]
        return dict(arm=legal[winners],lag=best,score=score[winners],n=a.sum(),excess=diff[eligible])
    keep=cluster.any(1)
    scores=[]
    for use in [dev&keep,~dev&keep]:
        values=freq[use].mean(-1)
        successor=follow[use].mean(-1)
        d=values[:,0]-values[:,1]
        scores.append(dict(spans=use.sum(),wins=(d>0).sum(),rate=values.mean(0),follow=successor.mean(0),gap=d.mean(),
            se=d.std()/len(d)**.5,ratio=successor.sum(0)/values.sum(0).clamp_min(1e-14)))
    return dict(blind=select(cluster),baseline=select(base),scope=scores,audit=tables,detail=freq.mean(-1),held=~dev,rows=cluster.sum(),
       assigned=keep.sum(),no_class=(~keep).sum(),duplicates=ids[valid].size(0)-ids[valid].unique(dim=0).size(0))
