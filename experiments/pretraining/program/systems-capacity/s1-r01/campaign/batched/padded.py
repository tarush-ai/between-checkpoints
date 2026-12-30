"""One causal right-padded prefill. No padding token can precede a valid query."""
import torch as t
from escrow import require
from three_batch import ThreeBatch,normalized,oracle,scores,summary,stats,extend_sites


class RightPadded(ThreeBatch):
    def __init__(self,tr,binding,z,core,attest):
        super().__init__(tr,binding,z,core,attest)
        self.ids=t.zeros((248,37),dtype=t.long,device=z['ids'].device)
        self.valid=t.zeros_like(self.ids,dtype=t.bool)
        for sl,x in [(slice(192),z['ids']), (slice(192,224),core['copy']['ids']),
                     (slice(224,248),core['natural']['ids'])]:
            self.ids[sl,:x.shape[1]]=x
            self.valid[sl,:x.shape[1]]=True
        require(self.valid.sum().item()==8192,'lengths')

    @t.no_grad()
    def fixed(self):
        require(not self.hooks and not t.is_autocast_enabled() and
                not t.backends.cuda.matmul.allow_tf32,'precision or live hooks')
        w=normalized(dict(self.tr.model.named_parameters()))
        z=self.z
        self.mark()
        y=w['wte.weight'][self.ids]
        rows,sites,copy,context,edges=[],[],[],[],[]
        for layer in range(16):
            y,v,_,q,k,_,_=oracle.block(w,layer,y,record=True)
            rows.append(v[:192,31].clone())
            sites.append(v[self.extra_rows,self.ends])
            copy.append(v[192:224].clone())
            context.append(v[224:,:36].contiguous())
            prob=((q[192:224,:,36:37]*k[192:224]).sum(-1)/(32**.5)).softmax(-1)
            edges.append(prob[...,13])
        values=t.stack(rows,1)
        last=oracle.rms(y[self.short_rows,z['q']])*w['ln_f.weight']
        self.mark()
        base=dict(N=values[:64].contiguous(),D=values[64:].contiguous(),
                  C=t.stack([a[:,36] for a in copy],1).contiguous(),edges=t.stack(edges,1),
                  scores=scores(w,last[64:],z['options']).contiguous(),
                  )
        self.mark()
        base['stats']=stats(values[:64],z['weight'])
        old=[]
        for name,res,layers in [('copy',y[192:224,36],copy),('natural',y[224:,35],context)]:
            lane=self.core[name]
            h=oracle.rms(res)*w['ln_f.weight']
            for side in t.stack(layers).chunk(2,1):
                old.append(summary(side.flatten(1,2).transpose(0,1)).flatten())
            old.append((h*(w['ff_out.weight'][lane['target']]-w['ff_out.weight'][lane['foil']])).sum(-1))
        old=t.cat(old)
        self.mark()
        extend_sites(base,z,t.stack(sites,2))
        require(all(x.dtype==t.float32 and t.isfinite(x).all() for x in [old,*base.values()]),
                'fixed values')
        self.mark()
        return old,base
