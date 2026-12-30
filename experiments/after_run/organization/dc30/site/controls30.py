from omit20 import *
from support20 import qualifier
import group14
def model(tr):return {k.removeprefix('transformer.'):p.detach() for k,p in tr.model.named_parameters()}
def reset(s,k):h.ref.restore_parent(s);return h.data(k+1)
def gate(s,k,first,units):
    results=[];tr=s.tr
    ids=units[2,32:36]
    assert visible()[2,ids].all()
    for no in (0,1,2):
        batch,m=reset(s,k)
        zero=t.zeros_like(m)
        use=m&(ar(2048)[None]%31==5)
        import contextlib
        cm=contextlib.nullcontext([]) if no==0 else group14.installed(tr.model.transformer.blocks[2],ids,zero if no==1 else use,m,no==2)
        print('DEBIT route',no,flush=True)
        with cm as logs:
            loss,ce,clip,raw,tap=intervention(tr,batch,m,zero,False,None)
        h.check.verify(tr,s.records[str(k+1)],batch,loss)
        assert restore.bits(ce,s.arch['CE']) and h.ref.state(tr)==first
        if not no:baseline=raw;original=clip
        assert len(raw)==len(baseline)==99
        assert all(restore.bits(a,b) for a,b in zip(raw,baseline)) and restore.bits(original,clip)
        results.append(dict(state=first,gradients=len(raw),log=t.stack(logs) if logs else [],clip=clip))
        del raw
    h.ref.restore_parent(s)
    return dict(units=ids,rows=results)
def pilot(s,k,first):
    tr=s.tr
    start=tick()
    x0,m0=h.data(k+1);u0,f0=h.data(k+2)
    flow,pick=qualifier(x0['input_ids'],m0,u0['input_ids'],f0,s.arch['CE'],300300+k)
    if not pick['pool']:return dict(flow=flow,passed=False,pool=0,used=0)
    i,j,p=[pick[tag].flatten() for tag in ('i','j','hom')]
    assert len(i)==2
    b,m=h.data(k+1);u,f=h.data(k+2)
    x,y=b['input_ids'],u['input_ids']
    def tokens(d):return d//2044,d%2044+3
    def target(x,i):
        row,pos=tokens(i)
        return x[row,pos+1]
    t0=target(x,i)
    assert t0[0]==t0[1] and t.equal(t0,target(y,j)) and t.equal(t0,target(y,p))
    same=t.zeros_like(m)
    same[:,:2047]=x[:,1:]==t0[0]
    mask=m.clone();mask[i//2044]=False
    def decoy(use):
        candidates=(mask&use).nonzero()
        dist=(s.arch['CE'][candidates[:,0],candidates[:,1]].double()-pick['loss'].mean()).abs()
        r,q=candidates[dist.argmin()]
        out=t.zeros_like(m)
        out[r,q]=True
        return out
    probes=t.cat([x[i//2044],y[j//2044],y[p//2044]])
    pos=t.cat([tokens(d)[1] for d in (i,j,p)])
    samey=probes[:,1:]==t0[0]
    other=~samey
    samey[ar(6),pos]=False
    a=t.zeros_like(m);b=t.zeros_like(m)
    a[tokens(i)[0][0],tokens(i)[1][0]]=True
    b[tokens(i)[0][1],tokens(i)[1][1]]=True
    z=t.zeros_like(a)
    arms=[z,z,a,b,a|b,decoy(same),decoy(~same),a,b]
    order=[0]+(1+at(8,203344+k)).tolist()
    responses={};metrics={};eps=[]
    parent=s.parent
    for no in order:
        h.ref.restore_parent(s)
        assert h.ref.state(tr)==parent
        v,m=h.data(k+1)
        print('DEBIT',no,flush=True)
        loss,ce,clips,grad,tap=intervention(tr,v,m,arms[no],False,baseclip if no>=7 else None)
        assert restore.bits(ce,s.arch['CE'])
        if no<2:
            h.check.verify(tr,s.records[str(k+1)],v,loss)
            assert h.ref.state(tr)==first
        ws=list(model(tr).values())
        if no==0:
            baseclip=clips[1];basegrad=grad;ref=[q.clone() for q in ws]
        diff=lambda x,y:t.stack([(a.double()-b).square().sum() for a,b in zip(x,y)]).sum().sqrt()
        metrics[no]=t.cat([clips,diff(grad,basegrad)[None],diff(ws,ref)[None],tap.sum(0)])
        rng=h.ref.rng(tr)
        with t.no_grad():scores,err=paired(model(tr),probes)
        assert rng==h.ref.rng(tr)
        responses[no]=scores
        eps.append(err)
        del grad
    raw=t.stack([responses[n]-responses[0] for n in range(9)])
    assert not raw[1].any()
    sel=raw[:,ar(6),pos].view(9,3,2)
    d=sel[2]-sel[3]
    rec=.5*(d[:,0]-d[:,1])
    gate=(rec[0]>.001)&(sel[2,0,0]>.001)&(sel[3,0,1]>.001)
    return dict(flow=flow,passed=gate,pool=pick['pool'],used=9,order=order,meta=t.stack([metrics[n] for n in range(9)]),
         scores=sel,reciprocal=.5*(d[:,0]-d[:,1]),synergy=sel[4]-sel[2]-sel[3],
         fpmax=t.stack(eps).max(),same_n=samey.sum(),spill=raw[:,samey].mean(1) if samey.any() else None,
         other=raw[:,other].mean(1),other_abs=raw[:,other].abs().mean(1),elapsed=tick()-start)
