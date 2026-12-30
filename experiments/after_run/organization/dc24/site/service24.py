"""DC23 P2 plus a separate same-use, full-forward audit, never part of rate timing."""
import os,json,time,contextlib,hashlib
from pathlib import Path
import torch as t
import historical as h, streams,device,native,native19,reference,v3,panel22
from capture19 import patch,share_prefix
from stream23 import validate,sentinel
from format19 import mask_data,redact,sha
from io19 import serialize
from live13 import observers
from publish23 import Publisher
class Service:
    def __init__(self,s,c,out,st):
        self.tr=s.tr;self.c=c;self.out=out
        self.audit=c['tag']=='audit'
        self.strict=c['line']=='D'
        self.meta=json.loads(Path('grant.json').read_bytes())['meta']
        self.panel,n=panel22.material(self.tr)
        assert not n
        if self.audit:
            self.original,n=panel22.material(self.tr)
            assert not n
        else:share_prefix(st,self.panel)
        self.labels,self.telemetry=observers({int(k):int(k) for k in s.records},self.tr.get_labels,-100,self.meta['labels'])
        self.valid=mask_data(h)
        out['axis_canary']=sentinel(self.valid,v3.fields(c['parent']+1))
        self.bind=self.meta['binding'] if self.strict else sha(('DC24-U-local-'+self.meta['binding']+'-'+str(os.getpid())).encode())
        out['binding']=self.bind
        self.calls=0
        def refs(params):
            self.calls+=1
            if self.calls%3:return native.gradients(params)
            assert all(p.grad is not None and p.grad.dtype==t.float32 for p in params)
            return [p.grad.detach() for p in params]
        patch(st,native19,'gradients',refs)
        patch(st,native19,'side',t.cuda.Stream())
        patch(st,device,'wire',self.wire)
        self.publisher=None
        self.offset=c.get('publish_from',0)
        if c.get('slots'):
            self.publisher=Publisher(dict(c,parent=c['parent']+self.offset,steps=c['steps']-self.offset))
        self.digests=[]
    def wire(self,k,b,m,p,info):
        assert b==self.bind and m=='P5'
        raw=serialize(k,b,m,p,info)
        fields=v3.fields(k)
        prev=raw.clone() if self.audit else None
        redact(raw,fields,self.valid)
        validate(raw,self.valid,fields,prev)
        if self.audit and self.strict:assert sha(memoryview(prev.cpu().numpy()))==self.meta['obs'][str(k)]
        return raw
    def recorder(self,panel):
        obj=device.Recorder(self.tr,panel,'P5',self.bind,lambda _:None)
        obj.first=self.c['parent']+1;obj.audit=False
        return obj
    def begin(self,k,b):
        mask=self.labels(b)
        if self.audit:
            # Nested Taps wrap the same CE cell. Restore the original callable for the
            # second installer, fan the actual scalar result to both transcripts.
            self.shadow=self.recorder(self.original)
            original=self.tr.loss_fn
            self.shadow.begin(k,b,mask,k)
            self.tr.loss_fn=original
        self.rec=self.recorder(self.panel)
        with contextlib.ExitStack() as st:
            patch(st,native,'Taps',native19.Taps)
            self.rec.begin(k,b,mask,k)
        if self.audit:
            reduced=self.tr.loss_fn
            def mirror(*a,**kw):
                r=reduced(*a,**kw)
                self.shadow.taps.sums.append(r[0].detach().clone())
                return r
            self.tr.loss_fn=mirror
    def detach(self):
        self.rec.detach()
        if self.audit:self.shadow.detach()
    def end(self,k,b,row,loss):
        meta=reference.telemetry_bytes(self.telemetry(self.tr,b,row,loss),k,k)
        if self.audit:
            before=h.ref.state(self.tr)
            original=self.shadow.end(meta)
            assert before==h.ref.state(self.tr)
            with contextlib.ExitStack() as st:
                share_prefix(st,self.panel)
                raw=self.rec.end(meta)
            assert before==h.ref.state(self.tr)
            fields=v3.fields(k)
            spans=[raw!=original]
            counts=t.stack([spans[0].narrow(0,f['offset'],f['bytes']).sum() for f in fields.values()])
            checks=dict(zip(fields,counts.tolist()))
            self.out['field_tests'].append(checks)
            assert not counts.any(),checks
            del self.shadow
        else:raw=self.rec.end(meta)
        self.digests.append(h.check.digest(raw))
        if self.publisher and k>self.c['parent']+self.offset:self.publisher.send_packet(raw,k)
        del self.rec
    def drain(self):
        if self.publisher:self.publisher.drain()
    def close(self):
        assert self.calls==3*self.c['steps']
        if self.publisher:self.out['packets']=self.publisher.close()
        self.out['records']=[bytes(v).hex() for v in t.stack(self.digests).tolist()]

def full_identity(tr,out):
    from contract import View
    # Reconstruct the state from native parameters and compare to every byte plane
    # of the immutable, already published DC23 full state. Never write a second copy.
    descriptor=h.doc('recovery_descriptor')
    data=t.frombuffer(bytearray(h.raw('recovery_snapshot')),dtype=t.uint8).cuda()
    m=descriptor['meta'];k=tr.global_step
    assert k==13940 and m['update']==k and descriptor['tier']=='full'
    tensors,meta=h.joint.export(tr,View(m['trajectory_id'],k,'post_update',k,tr.model,tr.optim,None,t.cuda.current_stream()))
    off=0;checks=[]
    for name,kind,shape,size in descriptor['layout']:
        v=tensors[name].contiguous().reshape(-1).view(t.uint8)
        assert v.numel()==size
        checks.append((v!=data[off:off+size]).sum())
        off+=size
    assert len(checks)==len(tensors)==396 and not t.stack(checks).any()
    for tag in ['trajectory_id','update','weight_step','phase','lr','cursor','groups','counters','kernels']:assert m[tag]==meta[tag],tag
    out['verified_snapshot']=dict(image=descriptor['sha256'],tensors=len(checks),step=k,zero_differences=True)
