"""Try grouped FP64 diagnostics using immutable pre- and post-update banks."""
import torch as t
import native,native19,streams
from v3 import require,SLICE
from bench21 import tick
from format19 import mask_data
from kernels23 import ms
from collections import defaultdict
import historical as h

@t.no_grad()
def grouped(self,original_sums=False):
    opt=self.tr.optim
    group=opt.param_groups[0]
    decay=group['weight_decay'];b1,b2=group['betas'];eps=group['eps'];eta=self.eta
    assert (decay,b1,b2,eps)==(.05,.9,.95,1e-8) and group['lr']==eta
    buckets=defaultdict(list)
    for i,(name,p) in enumerate(self.tr.model.named_parameters()):
        buckets[(tuple(p.shape),name.split('.')[-2])].append((i,name,p))
    sums=[None]*99;maxima=[None]*99;steps=[None]*99;checks=[];slices={}
    for key,items in buckets.items():
        def stack(fn):return t.stack([fn(i,p) for i,n,p in items])
        theta,g1,g,q=[stack(lambda i,p:values[i]) for values in (self.theta,self.g1,self.g,self.q)]
        post=stack(lambda i,p:p)
        m,v,n=[stack(lambda i,p:opt.state[p][name].cuda()) for name in ('exp_avg','exp_avg_sq','step')]
        checks.extend([(n.reshape(-1)==stack(lambda i,p:self.old[i]).reshape(-1)+1).all(),(q==g*self.c).all(),(v>=0).all()])
        theta,g1,g,q,post,m,v,n=[a.double() for a in (theta,g1,g,q,post,m,v,n)]
        n=n.view(len(items),*([1]*(g.ndim-1)))
        inc=g-g1;delta=post-theta
        u=-delta-eta*decay*theta
        ideal=-eta*decay*theta-eta*(m/(1-b1**n))/((v/(1-b2**n)).sqrt()+eps)
        residual=delta-ideal
        # Vectorize products, preserve a separate scalar reduction for each parameter if requested.
        def reduce(z):
            if original_sums:return t.stack([x.sum() for x in z.unbind()])
            return z.flatten(1).sum(1)
        su=t.stack([reduce(a.square()) for a in (q,g1,inc,g,theta,delta,u,m,v,residual,post)]
                    +[reduce(a*b) for a,b in ((g1,inc),(u,q),(g,delta),(theta,delta))],1)
        ma=t.stack([a.abs().flatten(1).amax(1) for a in (residual,g,delta)],1)
        for j,(i,name,p) in enumerate(items):sums[i],maxima[i],steps[i]=su[j],ma[j],n[j].reshape(())
        if '.blocks.' in items[0][1] and key[1] in ('ff_proj','ff_out'):
            for lane in ((0,1) if key[1]=='ff_proj' else (2,)):
                def select(x):return x.transpose(1,2) if lane==2 else x[:,lane*1536:(lane+1)*1536]
                a,b,d,f,r,mm,vv=map(select,(g,theta,delta,u,q,m,v))
                norm=lambda x:x.square().sum(2).sqrt()
                cos=(f*r).sum(2)/(norm(f)*norm(r))
                block=t.stack([norm(a),norm(b),norm(d),cos,norm(mm),norm(vv)],1).float()
                for j,(_,name,_) in enumerate(items):slices[lane,int(name.split('blocks.')[1].split('.')[0])]=block[j]
    require(len(slices)==48 and t.stack(checks).all(),'group checks')
    sliced=t.stack([slices[i,j] for i in range(3) for j in range(16)],1).view(6,3,16,1536)
    sliced[3].view(t.int32).masked_fill_(sliced[3].isnan(),0x7fc00000)
    s=t.stack(sums).sum(0)
    q,g1,g2,g,p,d,u,m,v,res,post=s[:11].sqrt().unbind()
    worst,mg,md=t.stack(maxima).amax(0).unbind()
    n=t.stack(steps)
    const=lambda x:s.new_tensor(x)
    numbers=[*self.sums,*self.div,const(1),self.norm,self.c,q,g1,g2,s[11],s[11]/(g1*g2),
             g/(g1+g2),p,d,s[12]/(u*q),m,v,res,s[13],s[14],post,worst,const(decay),
             const(b1),const(b2),const(eps),n.min(),n.max(),mg,md,const(0)]
    scalars=t.stack([a.double().reshape(()) for a in numbers])
    valid=t.ones(32,dtype=t.bool,device='cuda')
    valid[11]=g1*g2>0
    valid[12]=g1+g2>0
    valid[15]=u*q>0
    valid[31]=False
    scalars.masked_fill_(~valid,0)
    require(scalars.isfinite().all() and t.isfinite(s).all(),'optimizer finite')
    bits=(valid.long()<<t.arange(32,device='cuda')).sum()
    flags=t.zeros(32,device='cuda',dtype=t.int32)
    flags[:2]=self.mask.view(2,-1).sum(1)
    flags[2:7]=flags.new_tensor([196608,2047,4,99,1])
    flags[7]=bits
    params=t.zeros(128,device='cuda',dtype=t.uint8)
    params[:99]=31
    packed=t.cat((scalars.view(t.uint8),flags.view(t.uint8),params))
    return dict(zip(SLICE,sliced.unbind()),T512=packed)

class Optimizer:
    def __init__(self,s,c,out,st):
        self.tr=s.tr;self.out=out;self.valid=mask_data(h)
        out['optimizer']=[]
    def before(self,off,b,scope):
        mask=t.nn.functional.pad(self.tr.get_labels(b)!=-100,(0,1))
        draw=streams.draw_once(mask,self.tr.global_step+1)
        self.taps=native.Taps(self.tr,mask,streams.Native(draw,1),lambda _:None)
        self.taps.audit=False
        self.taps.arm()
        scope.callback(self.taps.close)
    @t.no_grad()
    def after(self,off,b):
        ref=self.taps.optimizer
        test=lambda:grouped(self.taps,self.out['item']['observer']=='test-repaired')
        a=ref();b=test()
        assert a.keys()==b.keys()
        d={}
        for k,x in a.items():
            z=b[k]
            if k=='T512':d[k]=int((x!=z).sum())
            else:d[k]=int(((x.view(t.int32)!=z.view(t.int32))&self.valid).sum())
        v=[ms(ref,3),ms(test,3)] if off%2==0 else [ms(test,3),ms(ref,3)][::-1]
        self.out['optimizer'].append(dict(changed=d,ref_ms=v[0],group_ms=v[1],parameters=99,eligible=int(self.valid.sum())))
    def close(self):pass
