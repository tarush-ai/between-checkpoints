"""Measurement over the three untouched control replays."""
from lab31 import *
class Meter:
    def __init__(self,B):
        self.B=B
        self.visible=visible().flatten()
        assert int(self.visible.sum())==23521
        self.rows=[];self.movement=[];self.tables=[];self.layers=[];self.challenge=[]
        self.lr=[]
    def before(self):
        out=[]
        for l in range(16):
            def get(field):
                return self.B.params[f'transformer.blocks.{l}.ff_{field}.weight']
            p,w=get('proj'),get('out')
            assert p.shape==(3072,384) and w.shape==(384,1536)
            if l==0:
                cfg,=[g for g in self.B.tr.optim.param_groups if any(q is p for q in g['params'])]
                assert cfg['betas'][0]==.9
                self.decay=cfg['lr']*cfg['weight_decay']
                self.lr.append([cfg['lr'],cfg['weight_decay']])
            def triplet(a):
                return t.stack((a.detach(),self.B.tr.optim.state[a]['exp_avg'],a.grad.detach()))
            out.append(t.cat([triplet(p).reshape(3,2,1536,384),triplet(w).mT[:,None]],1))
        self.snap=t.stack(out,2).flatten(2,3)[:,:,self.visible]
    def after(self):
        tr=self.B.tr;out=[]
        for l in range(16):
            def read(field):
                a=self.B.params[f'transformer.blocks.{l}.ff_{field}.weight']
                return t.stack([a.detach(),tr.optim.state[a]['exp_avg']])
            out.append(t.cat([read('proj').reshape(2,2,1536,384),read('out').mT[:,None]],1))
        step,mnew=t.stack(out,2).flatten(2,3)[:,:,self.visible].double()
        start,m,g=self.snap.double()
        del self.snap
        # Three FP32 lengths, FP64 decoding. Reference is the direct inner product of the actual clipped vectors.
        def length(x):return x.norm(dim=-1).float().double()
        a=.9*length(m);b=.1*length(g);c=length(mnew)
        twice=c.square()-a.square()-b.square()
        radius=2e-5*(a.square()+b.square())
        true=.18*(m*g).sum(-1)
        finite=(a*b>0)
        decide=(twice.abs()>radius)&finite
        hits=(twice.sign()==true.sign())&decide
        wrong=(decide&~hits)
        unresolved=finite&~decide
        opposed=(twice<0)&decide
        exact=(true<0)&decide
        delta=step-start
        signed=(delta*g).sum(-1)
        ox=signed>0
        clean=signed+self.decay*(start*g).sum(-1)>0
        outside=(twice-true).abs()>radius
        # Independent normalized law of cosines on the same three retained lengths.
        direct=t.nn.functional.cosine_similarity(g,m,dim=-1,eps=1e-100)
        alt=((c/(a+b).clamp_min(1.e-70)).square()-1)*(a+b).square()*.5+(a*b)
        dec2=(alt.abs()>radius/2)&finite
        check2=(dec2&((alt>0)!=(direct>0)))
        cols=[decide,hits,wrong,~finite,unresolved,opposed,exact,opposed&ox,ox,clean,outside,check2,dec2,dec2&(direct<0)]
        self.rows.append(t.stack(cols,2).sum(1))
        self.movement.append(t.stack([ox,clean]))
        self.challenge.append(t.stack([(twice-true).abs()/radius.clamp_min(1.e-70),t.abs(true)],-1).amax(1))
        # Matched realized step-length quartile within role and update, plus 4 cosine bins and an abstention bin.
        distance=delta.norm(dim=-1)
        cuts=t.quantile(distance,T([.25,.5,.75]),dim=1)
        size=(distance[None]>cuts[:,:,None]).sum(0)
        cosine=twice/(2*a*b).clamp_min(1.e-70)
        ix=(cosine[...,None]>T([-.25,0,.25])).sum(-1)
        bins=t.where(decide,ix,4)
        key=(ar(3)[:,None]*20+size*5+bins).flatten()
        def count(k):return t.bincount(k,minlength=60).reshape(3,4,5)
        self.tables.append(t.stack([count(key),count(key[ox.flatten()])],-1))
        mask=visible().sum(1)
        tails=t.stack([decide,opposed,wrong,ox,clean],-1).long().cumsum(1)[:,mask.cumsum(0)-1]
        self.layers.append(t.diff(tails,dim=1,prepend=t.zeros_like(tails[:,:1])))
    def result(self):
        counts=t.stack(self.rows)
        assert counts.shape==(20,3,14)
        phase=t.stack(self.movement).permute(1,2,0,3)
        def compare(a,b):
            # Ordered cross-events after an exclusive disagreement. Circular 5-step block rotations of B.
            other=t.stack([b.roll(k,0) for k in (0,5,10,15)])
            early=a[:-1]&~other[:,:-1]
            late=other[:,1:]&~a[1:]
            same=a&other
            return t.stack([early.sum((1,2)),(early&late).sum((1,2)),same.sum((1,2))],-1)
        block=t.stack([t.stack([compare(x[1],x[2]),compare(x[2],x[1]),compare(x[0],x[2]),compare(x[2],x[0])]) for x in phase])
        ratios=block[:,:,0,1]/block[:,:,0,0].double().clamp_min(1)
        controls=block[:,:,1:,1]/block[:,:,1:,0].double().clamp_min(1)
        win=(ratios>controls.amax(2))&(block[:,:,0,0]>0)
        layers=t.stack(self.layers).sum(0)
        totals=counts.sum(0)
        assert t.equal(layers.sum(1),totals[:,[0,5,2,8,9]])
        raw=t.stack(self.tables).sum(0)
        assert t.equal(raw[...,1].sum((1,2)),totals[:,8])
        return dict(roles='up gate writer',n=phase[0,0].numel(),all_tests=phase[0].numel(),
            columns='called matches wrong zero weak opposed true_opposed opposed_uphill uphill uphill_no_decay out_of_band alt_wrong alt_called alt_opposed',
            counts=totals,by_step=counts.sum(1),by_layer=layers,rates=self.lr,
            worst=t.stack(self.challenge).amax(0),patterns=block,chance=controls,observed=ratios,win=win,
            contingency=raw,all_roles=totals.sum(0))
