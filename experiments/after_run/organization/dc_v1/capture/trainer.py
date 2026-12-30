"""One exclusive trainer step. Only the injected trainer owner advances the clock."""
from contextlib import ExitStack

import torch as t

from .layout import DIAG, SLICE, require, Unsupported, checked, digest
from . import observer, sample


def short(name):
    return name.removeprefix("model.").removeprefix("transformer.")


def names(tr):
    return [(short(n),p) for n,p in tr.model.named_parameters()]


def roster(tr,s):
    d = checked(s)
    ps = names(tr)
    require([[name,list(p.shape),"f32"] for name,p in ps] == s["parameters"]
            and all(p.dtype == t.float32 and p.is_cuda and p.device == ps[0][1].device for _,p in ps)
            and len({p.data_ptr() for _,p in ps}) == len(ps), "live parameter order")
    groups = tr.optim.param_groups
    by_id = {id(p):n for n,p in ps}
    require(len(groups)==1 and len(groups[0]["params"])==len(ps)
            and {id(p) for p in groups[0]["params"]} == set(by_id)
            and digest([by_id[id(p)] for p in groups[0]["params"]]) == s["optimizer_order"],
            "optimizer order")
    check_policy(groups[0],s["optimizer"])
    dtype = {t.float32:"f32",t.float64:"f64",t.bfloat16:"bf16",t.int32:"i32",
             t.int64:"i64",t.uint8:"u8",t.bool:"bool8",t.uint32:"u32"}
    require([[short(n),list(x.shape),dtype.get(x.dtype)] for n,x in tr.model.named_buffers()]
            == s["buffers"] and all(x.device==ps[0][1].device for x in tr.model.buffers()),
            "live buffer roster")
    require(len(tr.model.transformer.blocks) == d["layers"], "block count")
    return ps


def check_policy(group, policy):
    require((group["weight_decay"],*group["betas"],group["eps"],group["max_grad_norm"]) ==
            tuple(policy[k] for k in ("decay","beta1","beta2","eps","clip"))
            and group["max_grad_norm_ratio"] is None and not group.get("amsgrad",False)
            and not group.get("maximize",False), "AdamW policy")


def gradients(ps):
    require(all(p.grad is not None and p.grad.dtype == t.float32 and p.grad.device==p.device
                for _,p in ps), "dense accumulated gradients")
    return [p.grad.detach().clone() for _,p in ps]


def scalar(v, device):
    if t.is_tensor(v):
        return v.detach().to(device=device,dtype=t.float64).reshape(()).clone()
    return t.tensor(v,device=device,dtype=t.float64)


@t.no_grad()
def geometry(tr,s,k):
    blocks = tr.model.transformer.blocks
    vectors, masks = [], []
    for layer,idx,_ in s["addresses"]:
        block = blocks[layer]
        roles = []
        for p,j in ((block.ff_proj.weight,idx+s["dims"]["product"]),
                    (block.ff_proj.weight,idx),(block.ff_out.weight,idx)):
            st = tr.optim.state.get(p)
            require(bool(st) == bool(k), "initial moment state")
            def vector(x):
                return x[:,j] if p is block.ff_out.weight else x[j]
            v = vector(p)
            roles.append(t.stack([v]+([vector(st[key]) for key in ("exp_avg","exp_avg_sq")]
                                      if st else [t.zeros_like(v),t.zeros_like(v)])))
        vectors.append(t.stack(roles,1))
        masks.append([bool(k)]*3)
    return dict(geometry=t.stack(vectors),moment_valid=t.tensor(masks,device=v.device,dtype=t.bool))


class Taps:
    def __init__(self,tr,s,k,fields,lr,loss_scale,mark,fused=None):
        self.tr,self.s,self.k,self.mark,self.fused = tr,s,k,mark,fused
        self.ps = roster(tr,s)
        self.d,self.policy = s["dims"],s["optimizer"]
        self.r,self.m = self.d["rows"],s["micro"]
        self.lr = lr
        require(loss_scale == self.policy["loss_scale"], "actual loss scale")
        self.samples = sample.Samples(s,fields)
        self.out = fields
        self.stack = ExitStack()
        self.ce,self.sums,self.div = [],[],[]
        self.activations,self.backward,self.pending = {},{},{}
        self.stage = "enter"
        self.first = None
        self.device = self.ps[0][1].device
        self.stream = t.cuda.current_stream(self.device)

    def check_stream(self):
        require(t.cuda.current_stream(self.device)==self.stream, "unexpected producer stream")

    def patch(self,obj,key,value):
        if key in vars(obj):
            self.stack.callback(setattr,obj,key,vars(obj)[key])
        else:
            self.stack.callback(delattr,obj,key)
        setattr(obj,key,value)

    def hook(self, tensor, callback):
        require(tensor.requires_grad and tensor.is_cuda, "detached or recomputed activation")
        self.stack.callback(tensor.register_hook(callback).remove)

    def attach(self, block, i):
        def entering(module,args):
            self.samples.take("x",i,self.first,args[0])

        def product(module,args,out):
            self.check_stream()
            start = self.first
            key = (start,i)
            require(key not in self.activations and start is not None and len(out)==self.m
                    and out.dtype==t.bfloat16, "product fired twice or wrong shape")
            pair = args[0].detach()
            if self.fused is not None and self.samples.plus:
                self.fused.gather(pair,out.detach(),self.out,start,i)
                self.samples.seen.update((f,i,start) for f in ("up","gate"))
                self.samples.take("product",i,start,out,already_sampled=True)
            else:
                up,gate = pair.chunk(2,-1)
                for name,a in (("up",up),("gate",gate),("product",out)):
                    self.samples.take(name,i,start,a)
            offset = (start % (self.r//2))*self.d["length"]
            self.activations[key] = observer.summary(out.detach(),offset)
            # The autograd graph owns this activation until its backward callback.
            # Drop the only observer view immediately there, even on failure.
            self.pending[key] = (out.detach(),out._version)

            @t.no_grad()
            def incoming(b):
                self.check_stream()
                a,version = self.pending.pop(key)
                require(a._version==version and key not in self.backward, "mutated product")
                self.samples.take("b",i,start,b)
                if self.s["recipe"]=="extended":
                    E,B,A = observer.sensitivity(a,b.detach(),self.s["engine"],
                                                 self.fused.reduce if self.fused else None)
                    self.backward[key] = (E.float(),B.float(),A.float())
                else:
                    E = t.stack([-(x.float()*g.float()).sum(0) for x,g in zip(a,b.detach())])
                    self.backward[key] = (E,0,0)
            self.hook(out,incoming)

        def post_add(module,args,out):
            start = self.first
            y = out[0] if isinstance(out,tuple) else out
            self.hook(y, lambda g: self.samples.take("g",i,start,g))

        if self.samples.plus:
            self.stack.callback(block.ff_norm.register_forward_pre_hook(entering).remove)
            self.stack.callback(block.register_forward_hook(post_add).remove)
        self.stack.callback(block.act.register_forward_hook(product).remove)

    def arm(self):
        tr = self.tr
        opt = tr.optim
        loss,micro = tr.loss_fn,tr.train_micro_batch
        if not getattr(loss,"__closure__",None):
            raise Unsupported("trainer fused CE closure")
        cell = dict(zip(loss.__code__.co_freevars,loss.__closure__)).get("cross_entropy_loss")
        if cell is None:
            raise Unsupported("unreduced fused CE unavailable")
        original = cell.cell_contents
        for i,block in enumerate(tr.model.transformer.blocks):
            self.attach(block,i)

        def unreduced(*args,**kwargs):
            result = original(*args,**kwargs)
            v = result[0]
            require(v.device==self.device and v.dtype==t.float32
                    and v.numel()==self.m*(self.d["length"]-1), "shifted fused CE")
            self.ce.append(v.detach().reshape(self.m,-1).clone())
            return result

        def reduced(*args,**kwargs):
            result = loss(*args,**kwargs)
            self.sums.append(result[0].detach().reshape(()).clone())
            return result

        def capture(batch,count):
            self.check_stream()
            start = self.m*len(self.div)
            require(self.stage=="enter" and start<self.r and not self.pending
                    and count==self.policy["denominator"] and
                    t.equal(batch["input_ids"],self.out["tokens"][start:start+self.m].long()),
                    "microbatch order, accumulation or denominator")
            if start == self.r//2:
                self.g1 = gradients(self.ps)
            self.first = start
            result = micro(batch,count)
            self.div.append(result[1].detach().reshape(()).clone())
            self.mark("micro_forward")
            return result

        clip,step = opt.clip_grads_and_collect_metrics,opt.step

        def clipping(*args,**kwargs):
            self.check_stream()
            require(self.stage=="enter" and not self.pending and len(self.div)*self.m==self.r,
                    "preclip boundary")
            self.g = gradients(self.ps)
            result = clip(*args,**kwargs)
            self.norm = result["total_grad_norm"].detach().to(self.device).reshape(()).clone()
            self.c = (self.policy["clip"]/(self.norm+1e-6)).clamp(max=1)
            self.stage = "clip"
            self.mark("clip")
            return result

        def advance(*args,**kwargs):
            self.check_stream()
            require(self.stage=="clip", "optimizer sequence")
            self.verify_training()
            group = opt.param_groups[0]
            check_policy(group,self.policy)
            require(group["lr"]==self.lr, "scheduler drift")
            self.q = gradients(self.ps)
            self.theta = [p.detach().clone() for _,p in self.ps]
            self.old = [scalar(opt.state[p]["step"] if opt.state.get(p) else 0,self.device)
                        for _,p in self.ps]
            # All entering-weight statistics finish on the producer stream before mutation.
            if self.samples.plus:
                self.out["estimates"] = observer.estimates(
                    self.out,tr.model.transformer.blocks,self.d["epsilon"],self.s["quiet"],
                    self.s["engine"]=="reference")
            result = step(*args,**kwargs)
            self.stage = "advanced"
            self.mark("optimizer")
            return result

        self.stack.callback(setattr,cell,"cell_contents",original)
        cell.cell_contents = unreduced
        self.patch(tr,"loss_fn",reduced)
        self.patch(tr,"train_micro_batch",capture)
        self.patch(opt,"clip_grads_and_collect_metrics",clipping)
        self.patch(opt,"step",advance)

    @t.no_grad()
    def verify_training(self):
        L,n = self.d["layers"], self.r//self.m
        require(not self.pending and
                len(self.activations)==len(self.backward)==n*L and
                len(self.samples.seen)==n*L*(6 if self.samples.plus else 1)
                and len(self.ce)==len(self.sums)==len(self.div)==n, "one full successful update")
        sums,div = t.stack(self.sums),t.stack(self.div)
        ce = t.cat(self.ce)
        require((ce[~self.out["M"][:,:-1]]==0).all() and
                t.equal(sums/self.policy["denominator"],div), "loss mask or division")
        self.out.update(CE=ce,micro_loss=t.stack((sums,div),1))

    @t.no_grad()
    def result(self):
        self.check_stream()
        require(self.stage=="advanced","optimizer not advanced")
        L = self.d["layers"]
        self.out["E"] = t.cat([t.stack([self.backward[start,i][0] for i in range(L)],1)
                               for start in range(0,self.r,self.m)])
        halves,totals = [],[None]*L
        for lo in (0,self.r//2):
            cols = []
            for i in range(L):
                acc, B, A = None, 0, 0
                for start in range(lo,lo+self.r//2,self.m):
                    acc = observer.combine(acc,self.activations[start,i])
                    _,b,a = self.backward[start,i]
                    B,A = B+b,A+a
                col = observer.finish(acc,self.r//2*self.d["length"])
                # Convert the location to batch coordinates before merging halves.
                global_acc = (*acc[:5],acc[5]+lo*self.d["length"],*acc[6:])
                totals[i] = observer.combine(totals[i],global_acc)
                if self.s["recipe"]=="extended":
                    col.update(B=B,A=A)
                cols.append(col)
            halves.append({k:t.stack([v[k] for v in cols]) for k in cols[0]})
        self.out.update({k:t.stack([v[k] for v in halves]) for k in halves[0]})
        full = [observer.finish(acc,self.r*self.d["length"]) for acc in totals]
        self.out.update({"full_"+k:t.stack([v[k] for v in full]) for k in full[0]})
        require(self.out["arg_valid"].all() and self.out["full_arg_valid"].all(),
                "nonfinite native observation")
        self.optimizer()
        return self.out

    def optimizer(self):
        opt, policy = self.tr.optim,self.policy
        check_policy(opt.param_groups[0],policy)
        decay,b1,b2,eps = (policy[k] for k in ("decay","beta1","beta2","eps"))
        sums,maxima,steps,checks,slices = [],[],[],[],{}
        for i,(name,p) in enumerate(self.ps):
            st = opt.state[p]
            n = scalar(st["step"],self.device)
            steps.append(n)
            checks.extend([(n==self.old[i]+1) & (n==self.k),
                           (self.q[i]==self.g[i]*self.c).all(),(st["exp_avg_sq"]>=0).all()])
            theta,g1,g,q,post,m,v = (a.double() for a in
                (self.theta[i],self.g1[i],self.g[i],self.q[i],p,st["exp_avg"],st["exp_avg_sq"]))
            inc,delta = g-g1,post-theta
            u = -delta-self.lr*decay*theta
            residual = -u+self.lr*(m/(1-b1**n))/((v/(1-b2**n)).sqrt()+eps)
            sums.append(t.stack([a.square().sum() for a in (q,g1,inc,g,theta,delta,u,m,v,residual,post)]
                                +[(a*b).sum() for a,b in ((g1,inc),(u,q),(g,delta),(theta,delta))]))
            maxima.append(t.stack([a.abs().max() for a in (residual,g,delta)]))
            if name.startswith("blocks.") and name.endswith(("ff_proj.weight","ff_out.weight")):
                layer = int(name.split(".")[1])
                for lane in ((0,1) if name.endswith("ff_proj.weight") else (2,)):
                    def select(a):
                        return a.T if lane==2 else a.chunk(2)[lane]
                    def norm(a):
                        return a.square().sum(1).sqrt()
                    a,p0,motion,f,r,mm,vv = map(select,(g,theta,delta,u,q,m,v))
                    cos = (f*r).sum(1)/(norm(f)*norm(r))
                    slices[lane,layer] = t.stack([norm(a),norm(p0),norm(motion),cos,norm(mm),norm(vv)]).float()
        require(t.stack(checks).all(), "optimizer update, moments or clipping mismatch")
        L = self.d["layers"]
        body = t.stack([slices[i,j] for i in range(3) for j in range(L)],1).reshape(len(SLICE),3,L,-1)
        body[3].view(t.int32).masked_fill_(body[3].isnan(),0x7fc00000)
        self.out.update(zip(SLICE,body.unbind()))
        s = t.stack(sums).sum(0)
        q,g1,g2,g,p,d,u,m,v,res,post = s[:11].sqrt().unbind()
        worst,mg,md = t.stack(maxima).amax(0).unbind()
        n = t.stack(steps)
        micro = self.out["micro_loss"].double().reshape(2,-1,2).sum(1)
        values = [*micro[:,0],*micro[:,1],policy["clip"],self.norm,self.c,q,g1,g2,s[11],
                  s[11]/(g1*g2),g/(g1+g2),p,d,s[12]/(u*q),m,v,res,s[13],s[14],post,worst,
                  decay,b1,b2,eps,n.min(),n.max(),mg,md,self.lr,policy["loss_scale"],policy["denominator"]]
        scalars = t.stack([scalar(x,self.device) for x in values])
        valid = t.ones(len(DIAG),device=self.device,dtype=t.bool)
        valid[11],valid[12],valid[15] = g1*g2>0,g1+g2>0,u*q>0
        scalars.masked_fill_(~valid,0)
        require(scalars.isfinite().all() and s.isfinite().all(), "optimizer numerics")
        self.out.update(diag=scalars,diag_valid=valid,
                        param_flags=t.full((len(self.ps),),31,device=self.device,dtype=t.uint8))


def observe(tr,s,k,batch,step,*,lr,loss_scale,mark,fused=None):
    """step() is 03's original single call. No loss, zero_grad, clipping or retries here."""
    require(tr.model.training and tr.global_step in (k-1,k) and batch["tokens"].is_cuda
            and batch["tokens"].device.index==t.cuda.current_device(), "entering trainer")
    before = t.cuda.get_rng_state(batch["tokens"].device)
    fields = sample.draw(s,k,**batch)
    require(t.equal(before,t.cuda.get_rng_state(batch["tokens"].device)), "draw changed RNG")
    taps = Taps(tr,s,k,fields,lr,loss_scale,mark,fused)
    try:
        with taps.stack:
            taps.arm()
            receipt = step()
    finally:
        taps.pending.clear()
    require(tr.global_step==k and receipt["step"]==k and receipt["advanced"] is True
            and t.equal(receipt["predictor_mask"],fields["M"]), "uncommitted or wrong support")
    return taps.result(),receipt

