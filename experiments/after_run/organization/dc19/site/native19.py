"""Read-only taps around the original Trainer methods. No second training loss."""
import torch as t
from contextlib import ExitStack
from v3 import SLICE,require
import streams
import contextlib
side=None
@contextlib.contextmanager
def observe(*inputs):
    if side is None:
        yield
        return
    side.wait_stream(t.cuda.current_stream())
    with t.cuda.stream(side):
        for value in inputs:value.record_stream(side)
        yield

def gradients(params):
    require(all(p.grad is not None and p.grad.dtype==t.float32 and p.grad.is_cuda for p in params),'missing gradient')
    return [p.grad.detach().clone() for p in params]

class Taps:
    def __init__(self,tr,mask,native,mark):
        self.tr,self.mask,self.native,self.mark=tr,mask,native,mark
        self.ps=list(tr.model.parameters())
        self.stack=ExitStack()
        self.ce,self.sums,self.div,self.a2,self.argmax=[],[],[],[],[]
        self.errors={}
        self.flags=[]
        self.stages=[]
        self.handles=[]
        self.audit=False
        self.confirmations={}

    def patch(self,obj,name,fn):
        prev=vars(obj).get(name)
        if name in vars(obj): self.stack.callback(setattr,obj,name,prev)
        else: self.stack.callback(delattr,obj,name)
        setattr(obj,name,fn)

    def arm(self):
        tr=self.tr
        opt=tr.optim
        require(len(self.ps)==99 and sum(x.numel() for x in self.ps)==76394880 and
                len(opt.param_groups)==1 and set(opt.param_groups[0]['params'])==set(self.ps),'group')
        for i,block in enumerate(tr.model.transformer.blocks):
            def forward(module,args,out,i=i):
                require(out.requires_grad and out.dtype==t.bfloat16 and out.is_cuda,'activation')
                mu=len(self.a2)//16
                a=out.detach()
                with t.no_grad(),observe(a):
                    if side is None:self.native.take(mu,i,out)
                    v=a.float().reshape(-1,1536)
                    magnitude=v.abs()
                    if side is not None:
                        f=self.native
                        assert mu*16+i==len(f.summaries) and f.k==1
                        f.summaries.append(t.stack((v.mean(0),magnitude.amax(0),(v>0).float().mean(0))))
                        f.sample.append(streams.x.training_layer(out,f.draw,mu,f.k))
                    idx=magnitude.argmax(0)
                    signed=v.gather(0,idx[None]).squeeze(0).signbit()
                    self.argmax.append((idx|(signed.long()<<17)).int())
                    self.a2.append(v.square().mean(0))
                    if self.audit and i in (0,7,15):
                        self.confirmations[f'A2/{mu}/{i}']=amplitude(a,self.a2[-1],self.argmax[-1])
                def effect(g):
                    require((mu,i) not in self.errors and g.dtype==a.dtype and g.shape==a.shape,'backward')
                    with t.no_grad(),observe(a,g):
                        self.errors[mu,i]=gate.signal(mu,i,a,g.detach()) if side is None else -(a.float()*g.detach().float()).sum(1)
                        if self.audit and i in (0,7,15):
                            self.confirmations[f'E/{mu}/{i}']=effect_check(a,g.detach(),self.errors[mu,i])
                self.handles.append(out.register_hook(effect))
            self.stack.callback(block.act.register_forward_hook(forward).remove)
        loss=tr.loss_fn
        cell=dict(zip(loss.__code__.co_freevars,loss.__closure__))['cross_entropy_loss']
        original=cell.cell_contents
        def unreduced(*args,**kw):
            result=original(*args,**kw)
            v=result[0]
            require(v.is_cuda and v.dtype==t.float32 and v.numel()==48*2047,'fused CE')
            self.ce.append(v.detach().view(48,2047).clone())
            return result
        self.stack.callback(setattr,cell,'cell_contents',original)
        cell.cell_contents=unreduced
        def reduced(*args,**kw):
            y=loss(*args,**kw)
            self.sums.append(y[0].detach().clone())
            return y
        self.patch(tr,'loss_fn',reduced)
        micro=tr.train_micro_batch
        def capture(batch,count):
            require(count==196608 and len(self.div)<2,'denominator')
            if self.div:
                self.mark('backward0')
                self.g1=gradients(self.ps)
            result=micro(batch,count)
            self.div.append(result[1].detach().clone())
            self.mark('forward'+str(len(self.div)-1))
            return result
        self.patch(tr,'train_micro_batch',capture)
        clip=opt.clip_grads_and_collect_metrics
        def clipping(*args,**kw):
            self.mark('backward1')
            self.g=gradients(self.ps)
            self.stages.append('clip')
            require(opt.param_groups[0]['max_grad_norm']==1 and opt.param_groups[0]['max_grad_norm_ratio'] is None,'clip')
            metrics=clip(*args,**kw)
            self.norm=metrics['total_grad_norm'].detach().cuda().reshape(())
            self.c=(1/(self.norm+1e-6)).clamp(max=1)
            self.mark('clip')
            return metrics
        self.patch(opt,'clip_grads_and_collect_metrics',clipping)
        step=opt.step
        def update(*args,**kw):
            self.stages.append('step')
            self.q=gradients(self.ps)
            self.theta=[p.detach().clone() for p in self.ps]
            self.old=[opt.state[p]['step'].detach().cuda().clone() if p in opt.state and opt.state[p]
                      else self.norm.new_zeros(()) for p in self.ps]
            self.eta=opt.param_groups[0]['lr']
            out=step(*args,**kw)
            self.mark('optimizer')
            return out
        self.patch(opt,'step',update)

    def close(self):
        if side is not None:t.cuda.current_stream().wait_stream(side)
        self.stack.close()
        for h in self.handles: h.remove()
        self.handles.clear()

    @t.no_grad()
    def result(self):
        require(self.stages==['clip','step'] and len(self.errors)==len(self.a2)==32
                and len(self.ce)==len(self.sums)==len(self.div)==2,'stage count')
        result=dict(CE=t.cat(self.ce),A2=t.stack(self.a2).view(2,16,1536),
                    arg=t.stack(self.argmax).view(2,16,1536),
                    E=t.stack([self.errors[i,j] for i in range(2) for j in range(16)]).view(2,16,48,1536)
                      .permute(0,2,1,3).reshape(96,16,1536))
        require(t.equal(result['CE'].masked_select(~self.mask[:,:-1]),t.zeros_like(result['CE'].masked_select(~self.mask[:,:-1])))
                and t.equal(t.stack(self.sums)/196608,t.stack(self.div)),'loss support')
        result.update(self.optimizer())
        return result

    def optimizer(self):
        opt=self.tr.optim
        group=opt.param_groups[0]
        decay=group['weight_decay']
        b1,b2=group['betas']
        eps=group['eps']
        require((decay,b1,b2,eps)==(.05,.9,.95,1e-8) and group['lr']==self.eta,'Adam')
        eta=self.eta
        sums,maxima,steps,checks=[],[],[],[]
        slices={}
        for i,(name,p) in enumerate(self.tr.model.named_parameters()):
            st=opt.state[p]
            n=st['step'].cuda().double().reshape(())
            steps.append(n)
            theta,g1,g,q,post,m,v=[a.double() for a in (self.theta[i],self.g1[i],self.g[i],self.q[i],p,st['exp_avg'],st['exp_avg_sq'])]
            checks.extend([n==self.old[i].reshape(())+1,(self.q[i]==self.g[i]*self.c).all(),(v>=0).all()])
            inc=g-g1
            delta=post-theta
            u=-delta-eta*decay*theta
            ideal=-eta*decay*theta-eta*(m/(1-b1**n))/((v/(1-b2**n)).sqrt()+eps)
            residual=delta-ideal
            sums.append(t.stack([a.square().sum() for a in (q,g1,inc,g,theta,delta,u,m,v,residual,post)]
                                +[(a*b).sum() for a,b in ((g1,inc),(u,q),(g,delta),(theta,delta))]))
            maxima.append(t.stack([a.abs().max() for a in (residual,g,delta)]))
            if '.blocks.' in name and name.endswith(('ff_proj.weight','ff_out.weight')):
                layer=int(name.split('blocks.')[1].split('.')[0])
                for lane in ((0,1) if name.endswith('ff_proj.weight') else (2,)):
                    def select(a):
                        return a.T if lane==2 else a[1536*lane:1536*(lane+1)]
                    a,b,d,f,r,mm,vv=map(select,(g,theta,delta,u,q,m,v))
                    norm=lambda x:x.square().sum(1).sqrt()
                    cos=(f*r).sum(1)/(norm(f)*norm(r))
                    slices[lane,layer]=t.stack([norm(a),norm(b),norm(d),cos,norm(mm),norm(vv)]).float()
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


# Independent CUDA confirmation code. No host analysis.
"""Disposable CUDA confirmations, separated from headline timing. Read-only tensors."""
import torch as t
from v3 import require

def gamma(depth,bits=24):
    u=2.**(-bits)
    require(0<=depth*u<1,'sum depth')
    return depth*u/(1-depth*u)

def check_float(actual,oracle,bound):
    require(actual.is_cuda and oracle.is_cuda and actual.dtype==t.float32 and oracle.dtype==t.float64 and
            actual.shape==oracle.shape and (bound>=0).all(),'shape')
    error=(actual.double()-oracle).abs()
    mask=(error>bound)|~oracle.isfinite()|~actual.isfinite()
    require(not mask.any(),'unexplained numerical error')
    # Count representable float steps using sign-aware order, retaining the sign change at zero.
    def ordered(v):
        i=v.contiguous().view(t.int32).long()
        return t.where(i<0,-2147483649-i,i)
    ulp=(ordered(actual)-ordered(oracle.float())).abs()
    ix=error.reshape(-1).argmax()
    relative=error/torch_floor(oracle.abs())
    return dict(count=actual.numel(),absolute=error.max().item(),relative=relative.max().item(),
                ulp=int(ulp.max()),flat_index=int(ix),bound=bound.reshape(-1)[ix].item(),
                signs=int((actual.signbit()!=oracle.signbit()).sum()))

def torch_floor(v):return v.clamp_min(t.finfo(t.float64).tiny)

def draw(mask,k,slots,ids):
    require(mask.is_cuda and mask.shape==(96,2048) and not mask[:,2047].any(),'support')
    g=t.Generator(device='cuda').manual_seed(619803+10_000_000+k)
    indices=[]
    for row in mask:
        perm=t.randperm(2048,device='cuda',generator=g)
        indices.append(perm.masked_fill(~row,2048).argmin())
    selected=t.stack(indices)
    rows=t.arange(96,device='cuda')
    count=mask.long().sum(1)
    valid=count>0
    word=slots[:,0,2]
    r=(k-1)*96+rows
    require(t.equal(slots[:,0,0],r) and t.equal(slots[:,0,1],r*2048) and
            t.equal((word&4095)-1,selected.masked_fill(~valid,-1)) and
            t.equal((word>>12)&1,valid.long()) and t.equal((word>>13)&1,rows//48) and
            t.equal((word>>14)&4095,count) and t.equal((word>>26)&15,valid.long()) and
            (word>>30==1).all(),'slot')
    pair=slots[:,0,3]
    require((pair[~valid]==-1).all() and t.equal(pair[valid]&0xffffffff,ids[rows[valid],selected[valid]])
            and t.equal(pair[valid]>>32,ids[rows[valid],selected[valid]+1]),'target')

@t.no_grad()
def effect_check(a,grad,observed):
    require(a.is_cuda and a.shape==grad.shape==(48,2048,1536) and
            a.dtype==grad.dtype==t.bfloat16,'rounded operands')
    z=-a.double()*grad.double()
    ref=z.transpose(1,2).contiguous().sum(2)
    # Upper bound uses the serial maximum reduction depth for any association.
    # Neither underflow nor overflow is silently rounded away from the error budget.
    budget=(gamma(2047)+gamma(2047,53)+gamma(1)*(1+gamma(2047)))*z.abs().sum(1)
    return check_float(observed,ref,budget+2048*2.**-126)

@t.no_grad()
def amplitude(a,a2,arg):
    require(a.is_cuda and a.dtype==t.bfloat16 and a.shape==(48,2048,1536),'native')
    v=a.reshape(-1,1536).T.contiguous().double()
    peak=v.abs().amax(1)
    places=t.arange(98304,device='cuda').expand_as(v)
    first=places.masked_fill(v.abs()!=peak[:,None],98304).amin(1)
    require(t.equal(arg.long()&131071,first) and
            t.equal(arg.long()>>17,v[t.arange(1536,device='cuda'),first].signbit().long()),'signed extremum')
    ref=v.square().sum(1)/98304
    depth=98303
    bound=(gamma(depth+2)+gamma(depth+2,53))*ref+2.**-125
    return check_float(a2,ref,bound)

def controls():
    require(t.cuda.device_count()==1 and t.cuda.get_device_name()=='NVIDIA H100 NVL' and
            t.cuda.get_device_properties(0).multi_processor_count==132,'device')
    import streams
    mask=t.zeros((96,2048),dtype=t.bool,device='cuda')
    mask[0,0]=True
    mask[1,2046]=True
    mask[2,1:2047]=True
    ids=t.arange(196608,device='cuda').reshape_as(mask)%50280
    ids[0,1]=50279
    ids[1,2047]=50279
    k=286
    r=96*(k-1)+t.arange(96,device='cuda')
    slots=streams.slots(streams.draw_once(mask,k),1,2048*r,r,ids)
    draw(mask,k,slots,ids)
    bad=slots.clone()
    bad[0,0,2]^=1
    shifted=slots.clone()
    shifted[1,0,2]-=1
    swapped=slots.clone()
    swapped[:2]=slots[:2].flip(0)
    for defect in (bad,shifted,swapped):
        try:draw(mask,k,defect,ids)
        except ValueError:pass
        else:raise ValueError('negative accepted')
    x=t.ones(4,device='cuda')
    try:check_float(x/2,x.double(),t.zeros_like(x))
    except ValueError:pass
    else:raise ValueError('scale accepted')
    return dict(draw=True,eos=True,position=True,empty=True,rejections=4)
