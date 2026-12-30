"""Additive F1.Jplus extension. No trainer, transport or optimizer mutation."""
import torch as t
from torch.nn import functional as F
import joint03 as j
from joint03 import check,indices as ar
import oracle

def causal_columns(q,k):
    l=q.size(2)
    pos=ar(l)
    score=(q@k.transpose(-1,-2))/(32**.5)
    return score.masked_fill(pos[None,:]>pos[:,None],-t.inf).softmax(-1)

@t.no_grad()
def one(w,ids,edit=None,scan=False,edges=False,reference=False):
    check(ids.is_cuda and ids.dtype==t.long and ids.shape[0]==1,"singleton only")
    x=w["wte.weight"][ids]
    ns=[]; att=[]; ref=[]
    for i in range(16):
        x,n,_,q,k,_,_=oracle.block(w,i,x,record=True,head=edit[1] if edit and edit[0]==i else None)
        ns.append(n)
        if scan:
            p=causal_columns(q,k)
            att.append(j.scan_columns(p)["mass"][0])
        if edges:
            edge=((q[:,:,-1:]*k).sum(-1)/(32**.5)).softmax(-1)[...,13]
            att.append(edge[0])
            if reference:
                ref.append(causal_columns(q,k)[0,:,-1,13])
    h=oracle.rms(x)*w["ln_f.weight"] if not edges else (oracle.rms(x[:,-1])*w["ln_f.weight"])[:,None]
    return h[0],t.stack(ns),t.stack(att) if att else None,t.stack(ref) if ref else None

def summary(x):
    return t.stack((x.mean(0),x.abs().amax(0),(x>0).float().mean(0)))

@t.no_grad()
def core_capture(w,core,raw=False,audit=False):
    vals=[]; full=[]; extra={}
    for name,n,length in [("copy",32,37),("natural",24,36)]:
        lane=core[name]
        check(lane["ids"].shape==(n,length) and lane["valid"].all()
              and lane["query"]==length-1,"core geometry")
        if name=="copy": check(lane["key"]==13,"copy key")
        last=[]; products=[]; edges=[]; refs=[]
        for row in lane["ids"].split(1):
            if name=="copy":
                h,x,e,r=one(w,row,edges=True,reference=audit)
                last.append(h[-1:])
                products.append(x)
                edges.append(e)
                if audit: refs.append(r)
            else:
                y,x,_=oracle.teacher(w,row,None)
                last.append(y)
                products.append(x)
        last=t.cat(last)
        x=t.cat(products,1)
        for side in x.chunk(2,1):
            vals.append(summary(side.flatten(1,2).transpose(0,1)).flatten())
        m=(last*(w["ff_out.weight"][lane["target"]]-w["ff_out.weight"][lane["foil"]])).sum(-1)
        vals.append(m)
        if name=="copy":
            extra.update(C=x[:,:,-1].transpose(0,1).contiguous(),edges=t.stack(edges))
            if audit:
                err=(extra["edges"]-t.stack(refs)).abs().amax()
                check(err<=1e-4,"all-block edge oracle")
        if raw: full.append(x.flatten())
    return t.cat(vals+full),extra

@t.no_grad()
def fixed(w,core,z,audit=False,raw=False):
    j.verify_panel(z)
    check(z["synthetic"]=="O only","opaque policy")
    check(all(v.is_cuda and v.dtype==t.float32 for v in w.values()),"fixed FP32")
    legacy,extra=core_capture(w,core,raw=raw,audit=audit)
    extra.update(j.capture(z,j.make_forward(w),w["ff_out.weight"],"singleton",True))
    shapes={"N":(64,16,1536),"stats":(3,16,1536),"D":(128,16,1536),
            "scores":(128,4),"C":(32,16,1536),"edges":(32,16,12)}
    check(set(extra)==set(shapes) and (raw or legacy.numel()*4==1179872),"fixed inventory")
    check(all(tuple(extra[k].shape)==v and extra[k].dtype==t.float32 for k,v in shapes.items()),
          "fixed shapes")
    check(t.stack([t.isfinite(q).all() for q in [legacy,*extra.values()]]).all(),"nonfinite P")
    return legacy,extra

def wire_parts(packet):
    """Contiguous CUDA views in append order. Queue holds these until staging ACK.
    Returns the original observations verbatim first. Metadata is a separate envelope.
    """
    start="legacy" not in packet
    p=packet["P"]
    fields=[("legacy",packet["core"] if start else packet["legacy"])]
    if not start:
        fields.append(("F",packet["F"]))
    if p is not None:
        fields.extend((name,p[name]) for name in ("N","stats","D","scores","C","edges"))
    check(all(x.dtype==t.float32 and x.is_cuda for _,x in fields),"wire types")
    parts=[(key,x.contiguous().view(t.uint8).flatten()) for key,x in fields]
    check(sum(v.numel() for _,v in parts)==(23521504 if start else
              33548512 if p is not None else 10027008),"wire payload length")
    return parts

def extend(Lanes):
    """Wrap the frozen legacy class. The caller must retain legacy data and all T records."""
    class JPlus(Lanes):
        def bind(self,z,manifest_id,expected_core):
            check(self.core is not None and len(manifest_id)==64 and not self.handles,"binding")
            for name in ("copy","natural"):
                for k in ("ids","valid","target","foil","document","offset"):
                    check(t.equal(self.core[name][k],expected_core[name][k]),"wrong legacy panel")
            j.verify_panel(z)
            self.z=z
            self.binding=manifest_id
            self.active=None
            self.last_attempt=-1

        def fixed(self,w,want_raw):
            legacy,self.P=fixed(w,self.core,self.z,raw=want_raw)
            return legacy

        def anchor(self,w):
            check(self.active is None and self.last_attempt==-1,"W0 phase")
            return dict(state=0,manifest=self.binding,core=self.fixed(w,False),P=self.P)

        def start_sample(self,k,attempt,mask,ids,origin):
            check(self.active is None and attempt>self.last_attempt and not self.handles,"F lifecycle")
            check(ids.is_cuda and ids.shape==mask.shape and ids.dtype==t.long
                  and origin.is_cuda and origin.shape==(96,) and origin.dtype==t.long,"source keys")
            draw=j.training_sample(mask,attempt)
            idx=draw["index"][:,0]
            valid=draw["valid"][:,0]
            row=ar(96)
            get=lambda d:t.where(valid,ids[row,idx.clamp_min(0)+d],-1)
            self.sample=dict(offset=origin.clone(),index=idx.clone(),n=draw["count"],m=draw["n1"],
                             valid=valid.clone(),observed=get(0),target=get(1))
            self.X=[]
            self.active=(k,attempt)
            self.last_attempt=attempt
            self.P=None
            super().begin(k)
            def make_hook(i):
                def read(module,args,out):
                    b=len(self.X)//16
                    check(i==len(self.X)%16 and b<2,"F order")
                    if not self.X: self.dtype=str(out.dtype)
                    check(self.dtype==str(out.dtype),"native dtype changed")
                    self.X.append(j.training_layer(out,draw,b,1).squeeze(1))
                return read
            for i,block in enumerate(self.tr.model.transformer.blocks):
                self.handles.append(block.act.register_forward_hook(make_hook(i)))

        @t.no_grad()
        def close_sample(self,accepted,mode,T):
            check(self.active is not None and len(self.X)==32 and not self.handles,"remove before close")
            k,attempt=self.active
            required={"attempt","before","after","accepted","tokens","mask","order","loss",
                      "optimizer","successor","verification","T_d","T_l"}
            check(required<=T.keys() and T["attempt"]==attempt and T["before"]==k-1
                  and T["after"]==k-1+int(accepted) and T["accepted"]==accepted,"T join")
            v=t.stack(self.X).view(2,16,48,1536).transpose(1,2).contiguous().view(96,16,1536)
            ok=self.sample["valid"]
            check(t.isfinite(v[ok]).all() and t.isnan(v[~ok]).all(),"F validity")
            legacy=super().end(k,mode) if accepted else t.stack(self.rows).flatten()
            check(t.isfinite(legacy).all() and (not accepted or self.P is not None),"legacy")
            if accepted and mode!="raw": check(legacy.numel()*4==1769696,"old payload")
            packet=dict(legacy=legacy,F=v,native=self.dtype,sample=self.sample,P=self.P,
                        manifest=self.binding,T=T)
            self.active=None
            return packet
    return JPlus
