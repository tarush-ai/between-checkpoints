"""Parallel BF16 product reductions with a versioned uncertainty stream."""
import torch as t
import triton
import triton.language as tl
from metrics18 import T,summary
from bench18 import tick
from format19 import asbytes,sha
from io19 import put
D='cuda'
@triton.jit
def _tile(X,G,E,M,A, B:tl.constexpr,C:tl.constexpr,PAIR:tl.constexpr):
    tile=tl.program_id(0)
    col=tl.program_id(1)*C+tl.arange(0,C)
    ix=(tile*B+tl.arange(0,B)[:,None])*1536+col[None,:]
    dest=tile*1536+col
    x=tl.load(X+ix).to(tl.float32)
    g=tl.load(G+ix).to(tl.float32)
    v=x*g
    tl.store(E+dest,-tl.sum(v,0))
    tl.store(M+dest,tl.sum(tl.abs(v),0))
    if PAIR:tl.store(A+dest,tl.sum(x*x,0))

def calc(x,g,B=128,C=64,pair=True):
    n=98304//B
    e=t.empty((n,1536),device=D)
    m=t.empty_like(e);a=t.empty_like(e)
    kern=_tile[(n,1536//C)](x.contiguous(),g.contiguous(),e,m,a,B,C,pair,num_warps=4)
    return e.view(48,-1,1536).sum(1),m.view(48,-1,1536).sum(1),a.mean(0)/B if pair else None,getattr(kern,'n_regs',None)
def bound(m):
    # Overestimate 2052 serial FP32 roundings and the error in the absolute sum.
    return m.double()*.000124+8192*2.**-126
def decide(x,g,e,m,available):
    r=bound(m)
    uncertain=available&((e.abs().double()<=r)|(~e.isfinite())|(~r.isfinite()))
    # Classify BF16 before any FP32 flush. A subnormal times a large
    # number cannot be covered by the absolute FP32 output allowance.
    for src in (x,g):
        mag=src.view(t.int16)&32767
        suspect=((mag>0)&(mag<128))|(mag>=32640)
        uncertain|=available&suspect.any(1)
    ids=uncertain.flatten().nonzero().flatten()
    out=e.clone()
    exc=[]
    for ix in ids.split(512):
        if not len(ix):continue
        row=ix//1536;col=ix%1536
        v=x[row,:,col].double()*g[row,:,col].double()
        z=-v.sum(1)
        cert=(z.abs()>v.abs().sum(1)*2.30e-13)&z.isfinite()
        cert=cert&z.float().isfinite()&(z.float().sign()==z.sign())
        out.flatten()[ix]=z.float()
        exc.append(t.stack([ix.double(),z,cert.double()],1))
    return out,t.cat(exc) if exc else t.empty((0,3),device=D,dtype=t.float64),r
class Gate:
    def __init__(self,valid):
        self.valid=valid
        self.draw=t.Generator(device='cuda').manual_seed(19955)
        self.uniform=[]
        self.forward=[];self.ledger=[];self.audit=[];self.sweep=[];self.all=[];self.onsets=[]
    def at(self,k,mask):
        self.k=k
        self.active=mask
        self.exceptions=[]
    @t.no_grad()
    def signal(self,mu,i,a,g):
        assert a.shape==g.shape==(48,2048,1536) and a.dtype==g.dtype==t.bfloat16
        use=self.valid[i][None]&self.active[48*mu:48*mu+48,None]
        e,m,_,_=calc(a,g,pair=False)
        y,exc,r=decide(a,g,e,m,use)
        if len(exc):
            exc[:,0]+=(16*mu+i)*48*1536
            self.exceptions.append(exc)
        if i==7 and self.k%5==0:
            if len(self.forward)<6:self.forward.extend(forward_test(a,self.valid[i],mu))
            self.probe(a,g,e,m,r,y,use)
        return y
    @t.no_grad()
    def probe(self,x,g,e,m,r,y,mask):
        truth=-(x.double()*g.double()).sum(1)[mask]
        v=e.double()[mask];pred=y.double()[mask];rad=r[mask]
        ref=-(x.float()*g.float()).sum(1)[mask].double()
        assert ((v-truth).abs()<=rad).all()
        threshold=truth.abs().median()
        flag=v.abs()<=rad
        unflagged=(~flag).nonzero().flatten()
        ids=unflagged[t.randperm(len(unflagged),generator=self.draw,device=D)[:512]]
        sampled=(pred[ids].sign()!=truth[ids].sign()).sum()
        self.uniform.append([len(ids),int(sampled)])
        assert sampled==0
        near=(v.abs()-threshold).abs()<=rad
        cert=~near
        assert t.equal(v[cert].abs()>threshold,truth[cert].abs()>threshold)
        top=lambda z:z.abs().topk(64).indices
        best=top(v)
        lower=(v.abs()-rad)[best].min()
        other=v.abs()+rad
        other[best]=-1
        separated=lower>other.max()
        if separated:assert t.isin(best,top(truth)).all()
        def score(q):
            return t.stack([(q.sign()!=truth.sign()).sum(),((q==0)&(truth!=0)).sum(),
               ((q.abs()>threshold)!=(truth.abs()>threshold)).sum(),
               ((q.diff().sign()!=truth.diff().sign())).sum(),(~t.isin(top(q),top(truth))).sum(),
               ((q.sort().values.diff()==0)).sum()])
        self.audit.append(t.stack([score(z) for z in (ref,v,pred,pred.bfloat16().double())]))
        self.all.append(t.stack([mask.sum(),flag.sum(),near.sum(),separated.long(),((v.sign()!=truth.sign())&~flag).sum()]))
        if self.sweep:return
        for b,c in [(64,32),(128,64),(256,32)]:
            for pair in (True,False):
                a,s,p,regs=calc(x,g,b,c,pair)
                tic=tick()
                for _ in range(10):a,s,p,_=calc(x,g,b,c,pair)
                dt=tick()-tic
                ok=(a[mask].double()-truth).abs()<=bound(s[mask])
                assert ok.all()
                self.sweep.append(dict(B=b,C=c,pair=pair,regs=regs,ten_s=dt,
                    A2_abs=float((p-x.double().reshape(-1,1536).square().mean(0)).abs()[mask.any(0)].max()) if pair else None))
        self.adverse()
    def commit(self):
        exc=t.cat(self.exceptions) if self.exceptions else t.empty((0,3),device=D,dtype=t.float64)
        b=asbytes(exc);name=f'e{self.k}.exception'
        put(name,b)
        self.ledger.append(dict(k=self.k,file=name,digest=sha(b),size=len(b),count=len(exc),abstain=int((exc[:,2]==0).sum())))
    def adverse(self):
        # All uncertain, signed zeros, cancellation, nonfinites, tiny and overflowing products.
        x=t.zeros((48,2048,1536),device=D,dtype=t.bfloat16)
        g=t.ones_like(x)
        x[:,0]=2.**26;x[:,123]=-2.**26;x[:,777]=-1
        x[:,:,1]=0;x[:,0,2]=float('inf');x[:,0,3]=float('nan')
        x[:,0,4]=2.**120;g[:,0,4]=2.**120
        x[:,:,5]=2.**-126;g[:,:,5]=2.**-12
        x[:,:,6]=0;x.view(t.int16)[:,0,6]=1;g[:,0,6]=2.**125
        e,m,_,_=calc(x,g,pair=False)
        tic=tick()
        y,exc,_=decide(x,g,e,m,t.ones_like(e,dtype=t.bool))
        dt=tick()-tic
        assert len(exc)==48*1536 and (y[:,0]==1).all()
        assert (exc[:,2].view(48,-1)[:,1:4]==0).all()
        assert t.isfinite(exc[:,1].view(48,-1)[:,4]).all()
        assert (exc[:,1].view(48,-1)[:,6]==-2.**-8).all()
        self.full=dict(n=len(exc),s=dt,abstain=int((exc[:,2]==0).sum()),overflow_fp32=int((~y.isfinite()).sum()))
    def close(self):
        return dict(uniform=self.uniform,forward=self.forward,exceptions=self.ledger,tests=t.stack(self.audit).sum(0).tolist(),sweep=self.sweep,
           checks=t.stack(self.all).sum(0).tolist(),stress=self.full)

@triton.jit
def _forward(X,A,S,P,Peak,I,B:tl.constexpr,C:tl.constexpr):
    tile=tl.program_id(0)
    col=tl.program_id(1)*C+tl.arange(0,C)
    row=tile*B+tl.arange(0,B)
    dst=tile*1536+col
    x=tl.load(X+row[:,None]*1536+col[None,:]).to(tl.float32)
    hi=tl.max(tl.abs(x),0)
    first=tl.min(tl.where(tl.abs(x)==hi[None,:],row[:,None],98304),0)
    tl.store(A+dst,tl.sum(x*x,0))
    tl.store(S+dst,tl.sum(x,0))
    tl.store(P+dst,tl.sum((x>0).to(tl.int32),0))
    tl.store(Peak+dst,hi)
    tl.store(I+dst,first)
@t.no_grad()
def forward_test(x,mask,mu):
    v=x.float().view(-1,1536)
    a0,s0,p0,i0=v.square().mean(0),v.mean(0),(v>0).sum(0),v.abs().argmax(0)
    results=[]
    for B,C in [(64,32),(128,64),(256,32)]:
        shape=(98304//B,1536)
        a,s,p,hi=[t.empty(shape,device=D) for _ in range(4)]
        i=t.empty(shape,device=D,dtype=t.int32)
        def call():
            k=_forward[(shape[0],1536//C)](x.contiguous(),a,s,p,hi,i,B,C,num_warps=4)
            pick=hi.argmax(0)
            idx=i.gather(0,pick[None]).squeeze().long()
            return k,a.mean(0)/B,s.mean(0)/B,p.sum(0),idx
        call()
        tic=tick()
        for _ in range(10):k,aa,ss,pp,ii=call()
        dt=tick()-tic
        assert t.equal(ii[mask],i0[mask]) and t.equal(pp[mask].long(),p0[mask])
        assert t.equal(v.gather(0,ii[None])[:,mask].view(t.int32),v.gather(0,i0[None])[:,mask].view(t.int32))
        results.append(dict(half=mu,b=B,c=C,ten_s=dt,registers=getattr(k,'n_regs',None),
            mean_mismatch=int(((ss!=s0)&mask).sum()),a2_mismatch=int(((aa!=a0)&mask).sum()),
            max_mean=float((ss-s0).abs()[mask].max())))
    return results
