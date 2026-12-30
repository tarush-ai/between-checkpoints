"""Reference worker adapter. Runs only inside a separately released CUDA trainer."""
import json
import os
from pathlib import Path
import torch as t
from escrow import (extent,canonical,digest,identity,ref,require,sha,syncdir)
import joint03 as x
import streams


def snapshot(tr,binding):
    """Build an independent full snapshot even at an observation-only step."""
    from contract import View
    from joint02 import export
    from state04 import Writer,FULL
    require(__debug__ and t.cuda.device_count()==1 and t.cuda.is_available(),'CUDA only')
    token=identity(binding)
    def save(folder,k,tier):
        if k==0:
            from origin import save_zero
            return save_zero(folder,tr,binding)
        require(k==tr.global_step and k>=1 and tier in ('full','weights'),'boundary')
        require(tr.global_train_examples_seen_this_epoch==96*k and tr.global_train_tokens_seen==196608*k,
                'cursor')
        view=View(token,k,'post_update',k,tr.model,tr.optim,None,t.cuda.current_stream())
        tensors,meta=export(tr,view)
        meta.update(driver=tr.reference_driver,sm=t.cuda.get_device_properties(0).multi_processor_count,config=binding['training'],runtime=binding['runtime'])
        if tier=='weights':
            tensors={k:v for k,v in tensors.items() if k.startswith('model/')}
            for key in FULL:
                meta.pop(key)
        writer=Writer(folder/'native',k-1,tier=tier,slots=2,sync=True)
        try:
            writer.capture(k,tensors,meta)
        finally:
            writer.close()
        for ext,name in [('bin','snapshot'),('json','state')]:
            os.link(folder/'native'/f'{k}.{ext}',folder/name)
        syncdir(folder)
        out={key:ref(folder/key) for key in ('snapshot','state')}
        require(writer.receipts[k]==out['state'][1],'writer receipt')
        require(json.loads((folder/'state').read_bytes())['sha256']==out['snapshot'][1],'writer bytes')
        return out
    return save


def restore(tr,binding,folder,k,parts):
    """Only after checking the controller's external pin and every object hash."""
    if k==0:
        from origin import check_zero
        return check_zero(folder,tr,binding,parts)
    from joint02 import resume
    from state04 import restore as load
    require(set(parts)=={'state','snapshot'},'unexpected restart parts')
    for key,value in parts.items():
        require(ref(folder/key)==value,'corrupt restart')
    doc=json.loads((folder/'state').read_bytes())
    meta=doc['meta']
    require(doc['schema']==1 and doc['tier']=='full' and doc['base'] is None and
            doc['unit']==0 and meta['attempt']==identity(binding) and
            meta['update']==meta['weight_step']==k and meta['runtime']==binding['runtime'] and
            meta['config']==binding['training'] and meta['sm']==132 and meta['driver']==tr.reference_origin_driver and meta['cursor']==k*96 and
            [doc['bytes'],doc['sha256']]==parts['snapshot'],'restart identity')
    native=folder/'verified'
    native.mkdir(mode=0o700)
    os.link(folder/'snapshot',native/f'{k}.bin')
    os.link(folder/'state',native/f'{k}.json')
    # The trainer must be the isolated, pinned Reference bootstrap. No external
    # pickle is trusted by self-description. Restore only an approved controller root.
    tensors,m=load(native,k,{k:parts['state'][1]})
    require(len(tr.optim.state)==len(list(tr.model.parameters())) and
            all(set(('exp_avg','exp_avg_sq','step'))<=set(tr.optim.state[p])
                for p in tr.model.parameters()),'need isolated populated Adam bootstrap')
    resume(tr,tensors,m)
    t.cuda.synchronize()
    require(tr.global_step==k,'resume cursor')


def framed(binding,k,draw,mask,native,tokens,products,telemetry,attempt):
    from framing import encode
    f=native.result()
    require(set(f)=={'summary','F'},'F fields')
    valid=draw['valid'][:,:1]
    require(t.isfinite(f['summary']).all() and t.isfinite(f['F'][valid]).all() and
            t.isnan(f['F'][~valid]).all(),'native finiteness')
    ids=x.indices(96)+(k-1)*96
    slots=streams.slots(draw,1,ids*2048,ids,tokens)
    p=dict(products)
    legacy=t.cat([f['summary'].flatten(),p.pop('core')])
    packet=dict(legacy=legacy,F=f['F'][:,0],P=p)
    return encode(binding,k,packet,attempt,telemetry,(slots,mask,native.dtype))


class Recorder:
    """Use the independently authenticated Eval adapter on a sealed binding-v2 panel."""
    def __init__(self,tr,binding,z,core,mode,attest):
        from live import verify
        from observe01 import normalized
        require(__debug__ and t.cuda.device_count()==1 and mode in ('singleton','one','two'),'scope')
        require(attest(z,core,mode)==binding['panel'],'panel and mode pin')
        require(z['layout']==binding['layout'] and z['contract']==binding['score'],'wrong layout')
        verify(z,normalized(dict(tr.model.named_parameters())))
        self.tr,self.binding,self.mode=tr,binding,mode
        self.z,self.core=z,core
        self.hooks=[]

    @t.no_grad()
    def fixed(self):
        from observe01 import normalized
        from live import fixed_v2
        w=normalized(dict(self.tr.model.named_parameters()))
        require(not self.hooks and not t.is_autocast_enabled() and
                not t.backends.cuda.matmul.allow_tf32,'precision or live hooks')
        return fixed_v2(w,self.core,self.z,self.mode)

    def initial(self):
        from framing import encode
        require(self.tr.global_step==0,'fresh W0 only')
        core,p=self.fixed()
        return encode(self.binding,0,dict(core=core,P=p),0,b'')

    @t.no_grad()
    def begin(self,k,batch,predictor_mask,attempt):
        require(not self.hooks and batch['input_ids'].shape==(96,2048),'batch')
        # Caller obtains this from the actual shifted loss labels, not token validity alone.
        require(predictor_mask.is_cuda and predictor_mask.dtype==t.bool and
                predictor_mask.shape==(96,2048) and not predictor_mask[:,-1].any() and
                not predictor_mask[~batch['instance_mask']].any(),'loss support')
        self.k,self.mask,self.attempt=k,predictor_mask.clone(),attempt
        self.draw=streams.draw_once(self.mask,attempt)
        self.native=streams.Native(self.draw,1)
        self.tokens=batch['input_ids'].clone()
        for i,block in enumerate(self.tr.model.transformer.blocks):
            def hook(module,args,out,i=i):
                self.native.take(len(self.native.summaries)//16,i,out)
            self.hooks.append(block.act.register_forward_hook(hook))
        require(len(self.hooks)==16,'architecture')

    def detach(self):
        for h in self.hooks:
            h.remove()
        self.hooks.clear()

    @t.no_grad()
    def end(self,telemetry):
        self.detach()
        require(self.tr.global_step==self.k and len(self.native.summaries)==32,'incomplete native')
        legacy,p=self.fixed()
        p=dict(p,core=legacy)
        return framed(self.binding,self.k,self.draw,self.mask,self.native,self.tokens,p,telemetry,self.attempt)


def accepted_step(spool,recorder,tr,row,labels,telemetry,attempt):
    """Single admitted update. Wire into the deterministic Reference ladder after bootstrap."""
    from check02 import batch,check,digest as gpu_digest,verify
    k=tr.global_step+1
    spool.begin(k)
    try:
        require(row['step']==k,'wrong Reference row')
        b=batch(k)
        check(k,dict(input=gpu_digest(b['input_ids']),mask=gpu_digest(b['instance_mask'])),row)
        recorder.begin(k,b,labels(b),attempt)
        tr.global_step+=1
        tr.global_train_examples_seen_this_epoch+=96
        tr.global_train_tokens_seen+=196608
        loss=tr.train_step(b,reduce_global_loss=tr.should_log_this_step())['train/CrossEntropyLoss']
        recorder.detach()
        verify(tr,row,b,loss)
        if hasattr(recorder,'checks'):
            recorder.checks(k,tr,recorder.native)
        data=recorder.end(telemetry_bytes(telemetry(tr,b,row,loss),k,attempt))
    except BaseException as exc:
        recorder.detach()
        spool.invalidate(exc)
        raise
    # Prefix through evidence excludes v2/v3 headers and control metadata.
    recorder.shared=sha(memoryview(data)[:38267104])
    spool.accepted(k,sha(canonical(row)),data)
    return loss


def eval_packet(binding,k,attempt,mask,ids,packet):
    """Bridge Eval's JPlus.close_sample to the same field layout without a second F draw."""
    from types import SimpleNamespace
    require(packet['layout']==binding['layout'] and packet['score']=='binding-v2','packet identity')
    require(binding['panel']==packet['manifest'] and mask.is_cuda and mask.dtype==t.bool
            and mask.shape==ids.shape==(96,2048) and not mask[:,-1].any(),'Eval binding')
    legacy=packet['legacy']
    require(legacy.numel()==442424 and legacy.is_cuda and legacy.dtype==t.float32,'legacy')
    sample=packet['sample']
    valid=sample['valid']
    idx=sample['index']
    require(t.equal(sample['offset'],(x.indices(96)+96*(k-1))*2048),'exposure')
    # Eval names eligible count n and selected count m. Preserve the actual counts.
    require(t.equal(sample['n'],mask.sum(1)) and t.equal(sample['m'],valid.long()) and
            t.equal(valid,mask.any(1)) and (idx[~valid]==-1).all() and
            ((idx[valid]>=0)&(idx[valid]<2047)).all() and mask[x.indices(96)[valid],idx[valid]].all(),
            'sample support')
    for d,name in enumerate(('observed','target')):
        require(t.equal(sample[name],t.where(valid,ids[x.indices(96),idx.clamp_min(0)+d],-1)),
                'sample ID')
    draw=dict(valid=valid[:,None],index=idx[:,None],count=sample['n'],n1=sample['m'])
    native=SimpleNamespace(dtype=packet['native'],result=lambda:dict(
        F=packet['F'][:,None],summary=legacy[:147456].view(2,16,3,1536)))
    products=dict(packet['P'],core=legacy[147456:])
    telemetry=telemetry_bytes(packet['T'],k,attempt)
    return framed(binding,k,draw,mask,native,ids,products,telemetry,attempt)


def telemetry_bytes(info,k,attempt):
    """Only deterministic T fields are part of replay. Keep timing traces outside the observation."""
    keys={'attempt','before','after','accepted','tokens','mask','order','loss',
          'optimizer','successor','verification','T_d','T_l'}
    require(keys<=info.keys() and info['before']==k-1 and info['after']==k
            and info['accepted'] is True and info['attempt']==attempt,'T join')
    raw=canonical(info)
    return (len(raw).to_bytes(4,'little')+raw).ljust(3584,b'\0')

