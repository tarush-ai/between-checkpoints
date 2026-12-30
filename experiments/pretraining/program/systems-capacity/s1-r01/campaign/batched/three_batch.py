"""Device-resident X32sites. One causal prefill per sequence length, no decoding."""
import torch as t
from escrow import require
from reference import Recorder
from observe01 import normalized
from screen import scores, stats
from production import summary
from live import extend_sites
import oracle


class ThreeBatch(Recorder):
    """Drop-in post-update recorder. A distinct binding prevents mixing old archives."""
    def __init__(self, tr, binding, z, core, attest):
        # 'one' is the short-panel grouping. The caller binds the full execution
        # plan and source in the runtime identity, separately from panel identity.
        super().__init__(tr, binding, z, core, 'one', attest)
        require(z['layout']=='X32sites' and len(z['ids'])==192, 'layout')
        for name, shape in [('copy',(32,37)),('natural',(24,36))]:
            lane=core[name]
            require(lane['ids'].is_cuda and lane['ids'].dtype==t.long and
                    tuple(lane['ids'].shape)==shape and lane['valid'].all() and
                    lane['query']==shape[1]-1 and lane['target'].is_cuda and lane['foil'].is_cuda,
                    'unpacked or invalid control')
        require(core['copy']['key']==13, 'copy key')
        self.short_rows=t.arange(192,device=z['ids'].device)
        self.extra_rows=z['b_ix'][:,None]
        self.ends=z['ends']
        self.marks=None

    def mark(self):
        if self.marks is not None:
            event=self.marks[self.mark_index]
            event.record()
            self.mark_index+=1

    @t.no_grad()
    def fixed(self):
        require(not self.hooks and not t.is_autocast_enabled() and
                not t.backends.cuda.matmul.allow_tf32,'precision or live hooks')
        w=normalized(dict(self.tr.model.named_parameters()))
        z=self.z
        self.mark()
        y=w['wte.weight'][z['ids']]
        rows,sites=[],[]
        for layer in range(16):
            y,product,*_=oracle.block(w,layer,y,record=True)
            rows.append(product[:,31].clone())
            sites.append(product[self.extra_rows,self.ends])
        last=oracle.rms(y[self.short_rows,z['q']])*w['ln_f.weight']
        values=t.stack(rows,1)
        extra=t.stack(sites,2)
        self.mark()
        # Preserve the two control groups and their original halves. Keep
        # every token until its all-position legacy reductions have finished.
        base={'N':values[:64].contiguous(),'D':values[64:].contiguous()}
        controls=[]
        for name in ('copy','natural'):
            lane=self.core[name]
            y=w['wte.weight'][lane['ids']]
            layers,edges=[],[]
            for layer in range(16):
                y,product,_,q,k,_,_=oracle.block(w,layer,y,record=True)
                layers.append(product)
                if name=='copy':
                    probability=((q[:,:,-1:]*k).sum(-1)/(32**.5)).softmax(-1)
                    edges.append(probability[...,13])
            residual=oracle.rms(y if name=='copy' else y[:,-1])*w['ln_f.weight']
            if name=='copy':
                residual=residual[:,-1]
                base['C']=t.stack([a[:,-1] for a in layers],1).contiguous()
                base['edges']=t.stack(edges,1)
            controls.append((lane,residual,t.stack(layers)))
            self.mark()
        # Only decision rows need vocabulary scores. The lexical residual is
        # at q30, while the archived lexical product is deliberately at q31.
        base['scores']=scores(w,last[64:],z['options']).contiguous()
        margins=[(h*(w['ff_out.weight'][lane['target']]-w['ff_out.weight'][lane['foil']])).sum(-1)
                 for lane,h,_ in controls]
        self.mark()
        base['stats']=stats(base['N'],z['weight'])
        old=[]
        for margin,(_,_,x) in zip(margins,controls):
            for side in x.chunk(2,1):
                old.append(summary(side.flatten(1,2).transpose(0,1)).flatten())
            old.append(margin)
        old=t.cat(old)
        self.mark()
        extend_sites(base,z,extra)
        require(all(x.dtype==t.float32 and t.isfinite(x).all() for x in [old,*base.values()]),
                'fixed values')
        self.mark()
        return old,base
