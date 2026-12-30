"""CUDA-only first-wave scout. Every reported value has a saved numerical input.

The instrumented FP32 decoder is compared to independently implemented reference
forwards before collecting scientific data. No trust_remote_code or pickle loads.
"""
import sys
import gc
import hashlib
import json
import math
from pathlib import Path
import platform
import re
import subprocess
import time
import traceback

import numpy as np
import torch
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from tokenizers import Tokenizer

OUT = Path(sys.argv[1]) if __name__ == '__main__' else Path('outputs')
PROTOCOL = json.loads(Path('data/scout-protocol.json').read_text())
SEED = PROTOCOL['seed']


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def log(**kw):
    print(json.dumps({'time':time.time(), **kw}), flush=True)


def cpu(t):
    return t.detach().float().cpu().numpy()


class Decoder:
    def __init__(self, spec, directory):
        self.spec, self.directory = spec, Path(directory)
        self.c = json.loads((self.directory/'config.json').read_text())
        self.w = {}
        for f in sorted(self.directory.glob('*.safetensors')):
            self.w.update(load_file(str(f), device='cuda'))
        if not self.w:
            raise RuntimeError('No safetensors checkpoint')
        self.w = {k:v.float() for k,v in self.w.items()}
        self.kind = 'mojo' if self.c.get('library')=='mojolearn' else ('olmo' if self.c.get('model_type')=='hf_olmo' else 'qwen')
        c=self.c
        self.layers=c.get('n_layers',c.get('num_hidden_layers'))
        self.heads=c.get('n_heads',c.get('num_attention_heads'))
        self.width=c.get('d_model',c.get('hidden_size'))
        self.hd=c.get('head_dim',self.width//self.heads)
        self.kv=c.get('n_kv',c.get('n_kv_heads',c.get('num_key_value_heads'))) or self.heads
        self.eps=c.get('rms_norm_eps',c.get('layer_norm_eps',1e-6))
        self.theta=c.get('rope_theta',10000.)
        self.norm_final = self.kind!='mojo'
        self.tok=Tokenizer.from_file(str(self.directory/'tokenizer.json'))
        self.vocab=self.tok.get_vocab_size()
        self.inv=1. / (self.theta ** (torch.arange(0,self.hd,2,device='cuda').float()/self.hd))
        self.embedding=self.get('embed' if self.kind=='mojo' else ('transformer.wte.weight' if self.kind=='olmo' else 'model.embed_tokens.weight'))
        self.unembed=self.get('lm_head' if self.kind=='mojo' else ('transformer.ff_out.weight' if self.kind=='olmo' else 'lm_head.weight'), fallback=self.embedding)
        self.ffsize=self.down(0).shape[1]
        self.selected=None

    def get(self, name, fallback=None):
        if name in self.w: return self.w[name]
        keys=[k for k in self.w if k.endswith('.'+name)]
        if len(keys)==1:return self.w[keys[0]]
        if fallback is not None and not keys:return fallback
        raise KeyError((name,keys,list(self.w)[:4]))

    def layer(self,i,name):
        prefix=f'block{i}.' if self.kind=='mojo' else (f'transformer.blocks.{i}.' if self.kind=='olmo' else f'model.layers.{i}.')
        return self.get(prefix+name)

    def down(self,i):
        return self.layer(i,{'mojo':'w_down','olmo':'ff_out.weight','qwen':'mlp.down_proj.weight'}[self.kind])

    def rms(self,x,w):
        return x * torch.rsqrt(x.pow(2).mean(-1,keepdim=True)+self.eps) * w

    def rope(self,x,positions):
        freqs=torch.outer(positions.float(),self.inv)
        emb=torch.cat((freqs,freqs),dim=-1)
        rot=torch.cat((-x[...,self.hd//2:],x[...,:self.hd//2]),dim=-1)
        return x*emb.cos()+rot*emb.sin()

    @torch.no_grad()
    def forward(self,ids, capture=False, intervention=None):
        b,t=ids.shape; x=self.embedding[ids]; positions=torch.arange(t,device=ids.device)
        mask=torch.ones(t,t,device=ids.device,dtype=torch.bool).triu(1)
        record={'gate':[],'up':[],'product':[],'residual':[],'residual_max':[],
                'residual_median':[],'channel_max':[],'attention':[],'induction':[]}
        for i in range(self.layers):
            if self.kind=='olmo':
                y=self.rms(x,self.layer(i,'attn_norm.weight'))
                q,k,v=F.linear(y,self.layer(i,'att_proj.weight')).split([self.heads*self.hd,self.kv*self.hd,self.kv*self.hd],-1)
                ow=self.layer(i,'attn_out.weight')
            else:
                y=self.rms(x,self.layer(i,'norm1_w' if self.kind=='mojo' else 'input_layernorm.weight'))
                q,k,v=[F.linear(y,self.layer(i,n)) for n in
                       (['w_q','w_k','w_v'] if self.kind=='mojo' else ['self_attn.q_proj.weight','self_attn.k_proj.weight','self_attn.v_proj.weight'])]
                ow=self.layer(i,'w_o' if self.kind=='mojo' else 'self_attn.o_proj.weight')
            q=q.view(b,t,self.heads,self.hd).transpose(1,2)
            k=k.view(b,t,self.kv,self.hd).transpose(1,2)
            v=v.view(b,t,self.kv,self.hd).transpose(1,2)
            if self.kind=='qwen':
                q=self.rms(q,self.layer(i,'self_attn.q_norm.weight'))
                k=self.rms(k,self.layer(i,'self_attn.k_norm.weight'))
            q,k=self.rope(q,positions),self.rope(k,positions)
            if self.kv!=self.heads:
                k=k.repeat_interleave(self.heads//self.kv,dim=1)
                v=v.repeat_interleave(self.heads//self.kv,dim=1)
            a=(q@k.transpose(-1,-2)/math.sqrt(self.hd)).masked_fill(mask,float('-inf')).softmax(-1)
            heads=a@v
            if intervention and intervention.get('layer')==i and intervention['type']=='head':
                heads=heads.clone();heads[:,intervention['unit']]*=intervention['dose']
            x=x+F.linear(heads.transpose(1,2).reshape(b,t,-1),ow)
            if self.kind=='olmo':
                y=self.rms(x,self.layer(i,'ff_norm.weight'))
                up,gate=F.linear(y,self.layer(i,'ff_proj.weight')).chunk(2,-1)
            else:
                y=self.rms(x,self.layer(i,'norm2_w' if self.kind=='mojo' else 'post_attention_layernorm.weight'))
                gate=F.linear(y,self.layer(i,'w_gate' if self.kind=='mojo' else 'mlp.gate_proj.weight'))
                up=F.linear(y,self.layer(i,'w_up' if self.kind=='mojo' else 'mlp.up_proj.weight'))
            product=F.silu(gate)*up
            if intervention and intervention.get('layer')==i:
                kind=intervention['type']
                if kind=='neuron':
                    product=product.clone();product[:,:,intervention['unit']]*=intervention['dose']
                elif kind=='quadrant':
                    # Match count and magnitude bins per document; all selection uses baseline local activations.
                    quad=(gate<0).long()*2+(up<0).long()
                    eligible=product.abs()<=intervention['threshold']
                    target=eligible & (quad==intervention['quadrant'])
                    if intervention.get('matched'):
                        chosen=torch.zeros_like(target)
                        edges=intervention['edges']
                        for lo,hi in zip(edges[:-1],edges[1:]):
                            bucket=(product.abs()>=lo)&(product.abs()<hi)
                            for bi in range(b):
                                count=int((target[bi]&bucket[bi]).sum())
                                ix=(eligible[bi]&~target[bi]&bucket[bi]).flatten().nonzero().flatten()
                                if ix.numel() and count:
                                    # Fixed pseudorandom ranking; matched count may be lower when donors unavailable.
                                    perm=torch.randperm(ix.numel(),generator=intervention['generator'],device='cuda')
                                    chosen[bi].view(-1)[ix[perm[:count]]]=True
                        target=chosen
                    record['ablated_count']=cpu(target.sum((1,2)))
                    record['ablated_abs_sum']=cpu((product.abs()*target).sum((1,2)))
                    product=product.masked_fill(target,0.)
            if capture:
                ix=self.selected[i]
                for name,value in [('gate',gate),('up',up),('product',product)]:record[name].append(cpu(value[:,:,ix]))
                query=torch.arange(16,t,device='cuda')
                # Three separately reproducible observational metrics for every head.
                sink=a[:,:,16:,0].mean(-1)
                lag1=a[:,:,query,query-1].mean(-1)
                lag2=a[:,:,query,query-2].mean(-1)
                record['attention'].append(cpu(torch.stack((sink,lag1,lag2),-1)))
                if t==64:
                    qpos=torch.arange(32,63,device='cuda');kpos=qpos-31
                    record['induction'].append(cpu(a[:,:,qpos,kpos].mean(-1)))
            x=x+F.linear(product,self.down(i))
            if capture:
                # All-channel extrema and prespecified channels; no hidden summary-only selection.
                record['residual'].append(cpu(x[:,:,:min(128,self.width)]))
                record['residual_max'].append(cpu(x.abs().amax(-1)))
                record['residual_median'].append(cpu(x.abs().median(-1).values))
                record['channel_max'].append(cpu(x.abs().amax(1)))
        record['final_rms']=cpu(x.pow(2).mean(-1).sqrt())
        if self.norm_final:x=self.rms(x,self.get('transformer.ln_f.weight' if self.kind=='olmo' else 'model.norm.weight'))
        logits=F.linear(x,self.unembed)
        if capture:
            for name in ['gate','up','product','residual','residual_max','residual_median','channel_max','attention','induction']:
                if record[name]:record[name]=np.stack(record[name],axis=1)
                else:record.pop(name)
        return logits,record

    @torch.no_grad()
    def reference(self,ids):
        if self.kind=='mojo':
            from mojo_reference import Model
            reference=Model(self.c,self.w).cuda().eval()
            output=reference(ids)
        else:
            if self.kind=='olmo':import hf_olmo  # registers the packaged reference architecture
            from transformers import AutoModelForCausalLM
            reference=AutoModelForCausalLM.from_pretrained(str(self.directory),torch_dtype=torch.float32,
                trust_remote_code=False, **({'attn_implementation':'eager'} if self.kind=='qwen' else {})).cuda().eval()
            output=reference(ids,use_cache=False).logits
        del reference
        return output


def metrics(logits, ids, info, classes=None, baseline=None):
    logits=logits[:,:-1].float();target=ids[:,1:]
    lp=logits.log_softmax(-1);prob=lp.exp()
    nll=-lp.gather(-1,target.unsqueeze(-1)).squeeze(-1)
    entropy=-(prob*lp).sum(-1)
    rank=(logits>logits.gather(-1,target.unsqueeze(-1))).sum(-1)+1
    result={'nll':cpu(nll),'entropy':cpu(entropy),'target_rank':cpu(rank),
            'final_rms':info['final_rms'][:,:-1]}
    if classes:
        for name,ix in classes.items():result[name]=cpu(prob[:,:,ix].sum(-1))
    if baseline is not None:
        blp=baseline[:,:-1].float().log_softmax(-1)
        result['kl_from_baseline']=cpu((blp.exp()*(blp-lp)).sum(-1))
    for name in ('ablated_count','ablated_abs_sum'):
        if name in info:result[name]=info[name]
    return result


def articles():
    from datasets import load_dataset
    revision=json.loads(Path('data/wikitext.json').read_text())['revision']
    ds=load_dataset('Salesforce/wikitext','wikitext-2-raw-v1',split='train',revision=revision)
    docs=[];title=None;parts=[]
    for row in ds:
        line=row['text'].strip()
        if re.match(r'^= [^=].*[^=] =$' ,line):
            if title and parts:docs.append({'title':title,'text':'\n'.join(parts)})
            title=line;parts=[]
        elif line and title:parts.append(line)
    if title and parts:docs.append({'title':title,'text':'\n'.join(parts)})
    unique={hashlib.sha256(d['text'].encode()).hexdigest():d for d in docs}
    order=np.random.default_rng(SEED).permutation(len(unique))
    items=list(unique.items())
    result=[{'sha256':items[i][0],**items[i][1]} for i in order]
    write_json(OUT/'dataset-provenance.json',{'repo':'Salesforce/wikitext','revision':revision,
               'config':'wikitext-2-raw-v1','split':'train','license':'CC-BY-SA-3.0 / GFDL',
               'distinct_articles':len(result),'selection_seed':SEED})
    return result


def save_npz(path,**arrays):
    np.savez_compressed(path,**arrays)


def pick_units(model, rng):
    # Entropy candidate matches the original high-write-norm / low direct-logit-variance heuristic.
    down=model.down(model.layers-1)
    uw=model.unembed
    final_weight=model.get('model.norm.weight' if model.kind=='qwen' else 'transformer.ln_f.weight') if model.norm_final else torch.ones(model.width,device='cuda')
    directions=uw@(down*final_weight[:,None])
    norms=down.norm(dim=0)
    variance=directions.var(dim=0,unbiased=False)
    norm_gate=norms>=torch.quantile(norms,.9)
    ent_score=variance/(norms.square()+1e-12)
    entropy_unit=int(ent_score.masked_fill(~norm_gate,float('inf')).argmin())
    token_unit=int(directions.std(dim=0).argmax())
    # Random late-layer comparator excluding the top norm decile.
    pool=torch.where(~norm_gate)[0].cpu().numpy()
    random_unit=int(rng.choice(pool))
    classes={'class_positive':torch.topk(directions[:,token_unit],64).indices.tolist(),
             'class_negative':torch.topk(-directions[:,token_unit],64).indices.tolist()}
    selected=[]
    for i in range(model.layers):
        ix=set(rng.choice(model.ffsize,PROTOCOL['sampled_neurons_per_layer'],replace=False).tolist())
        if i==model.layers-1:ix.update((entropy_unit,token_unit,random_unit))
        selected.append(sorted(ix))
    # Preserve rectangular captures while retaining all special candidates.
    width=max(map(len,selected))
    for ix in selected:
        ix.extend([j for j in range(model.ffsize) if j not in ix][:width-len(ix)])
        ix.sort()
    model.selected=selected
    return {'sampled_units':selected,'entropy_unit':entropy_unit,'token_unit':token_unit,
            'random_unit':random_unit,'classes':classes,'layer':model.layers-1,
            'entropy_candidate_output_norm':float(norms[entropy_unit]),
            'entropy_candidate_logit_variance':float(variance[entropy_unit])}


def evaluate(spec, docs):
    start=time.time();dest=OUT/spec['id'];dest.mkdir()
    directory=snapshot_download(spec['model'],revision=spec['revision'],
        allow_patterns=['*.safetensors','config.json','tokenizer.json','tokenizer_config.json','special_tokens_map.json'])
    model=Decoder(spec,directory)
    write_json(dest/'weights.json',{f.name:hashlib.file_digest(f.open('rb'),'sha256').hexdigest()
               for f in Path(directory).glob('*') if f.is_file()})
    write_json(dest/'config.json',model.c)
    rng=np.random.default_rng(SEED)
    units=pick_units(model,rng);write_json(dest/'units.json',units)
    chosen=[];tokenized=[]
    for doc in docs:
        ids=model.tok.encode(doc['text'],add_special_tokens=False).ids
        if len(ids)>=PROTOCOL['tokens_per_document']:
            chosen.append(doc);tokenized.append(ids[:PROTOCOL['tokens_per_document']])
        if len(chosen)==PROTOCOL['natural_documents']:break
    if len(chosen)!=128:raise RuntimeError('Too few independent articles')
    write_json(dest/'documents.json',chosen)
    ids=torch.tensor(tokenized,device='cuda',dtype=torch.long)
    # Reference comparison uses natural language, repeated tokens, and random tokens.
    fixture=torch.cat((ids[:1,:64],ids[1:2,:64],torch.full_like(ids[:1,:64],int(ids[0,20]))))
    ours,_=model.forward(fixture)
    ref=model.reference(fixture)
    err=(ours-ref).abs()
    control={'reference_max_abs_logit_error':float(err.max()),'reference_mean_abs_logit_error':float(err.mean()),
             'reference_top1_agreement':float((ours.argmax(-1)==ref.argmax(-1)).float().mean()),
             'reference_allclose':bool(torch.allclose(ours,ref,atol=3e-3,rtol=3e-4)),
             'reference_scope':'released FP32 inference implementation, not historical training kernels'}
    save_npz(dest/'reference-logits.npz',ids=cpu(fixture),instrumented=cpu(ours),reference=cpu(ref))
    noop,_=model.forward(fixture,intervention={'type':'neuron','layer':0,'unit':0,'dose':1.})
    restored,_=model.forward(fixture)
    control.update(identity_max_abs_error=float((ours-noop).abs().max()),restored_max_abs_error=float((ours-restored).abs().max()))
    write_json(dest/'adapter-controls.json',control)
    if not control['reference_allclose'] or control['identity_max_abs_error']!=0 or control['restored_max_abs_error']!=0:
        raise RuntimeError('Adapter reference/identity/restoration check failed')
    del ours,ref,noop,restored;gc.collect();torch.cuda.empty_cache()
    # Profile pure forward paths; data capture and intervention loops use batch=1 to bound host RAM/egress.
    profile=[]
    for batch in [1,2,4,8,16]:
        torch.cuda.reset_peak_memory_stats();begin=time.time()
        out,_=model.forward(ids[:batch]);torch.cuda.synchronize()
        profile.append({'batch':batch,'seconds':time.time()-begin,'peak_bytes':torch.cuda.max_memory_allocated()})
        del out
    write_json(dest/'profile.json',profile)
    natural=[];base_metrics=[]
    for d in range(len(chosen)):
        out,cap=model.forward(ids[d:d+1],capture=True)
        cap['ids']=cpu(ids[d:d+1]).astype(np.int64)
        save_npz(dest/f'natural-{d:03d}.npz',**cap)
        base_metrics.append(metrics(out,ids[d:d+1],cap,units['classes']))
        if d%16==0:log(model=spec['id'],phase='natural',document=d)
        if d<64:natural.append(cap['product'])
    save_npz(dest/'baseline-metrics.npz',**{k:np.concatenate([a[k] for a in base_metrics]) for k in base_metrics[0]})
    # Freeze magnitude thresholds on discovery only. Quantiles are per sampled late-layer product.
    discovery=np.concatenate(natural,axis=0)
    threshold=float(np.quantile(np.abs(discovery[:,-1]),.5))
    edges=np.linspace(0,threshold+1e-8,11).tolist()
    units.update(quadrant_threshold=threshold,quadrant_edges=edges)
    write_json(dest/'units.json',units)
    del discovery,natural
    for name,unit in [('entropy',units['entropy_unit']),('token',units['token_unit']),('random',units['random_unit'])]:
        if name=='entropy' and not model.norm_final:continue
        for dose in [0.,2.]:
            all_metrics=[]
            for d in range(64,128):
                baseline,baseinfo=model.forward(ids[d:d+1])
                out,info=model.forward(ids[d:d+1],intervention={'type':'neuron','layer':model.layers-1,'unit':unit,'dose':dose})
                all_metrics.append(metrics(out,ids[d:d+1],info,units['classes'],baseline))
            save_npz(dest/f'intervention-{name}-{dose:g}.npz',**{k:np.concatenate([a[k] for a in all_metrics]) for k in all_metrics[0]})
            log(model=spec['id'],phase='neuron_intervention',name=name,dose=dose)
    # Quadrants are gate/up signs: 0 ++, 1 +-, 2 -+, 3 --. Q3 in the paper is index 3 here.
    for quadrant in range(4):
        for matched in [False,True]:
            all_metrics=[]
            generator=torch.Generator(device='cuda').manual_seed(SEED+quadrant)
            for d in range(64,128):
                baseline,_=model.forward(ids[d:d+1])
                out,info=model.forward(ids[d:d+1],intervention={'type':'quadrant','layer':model.layers-1,
                    'threshold':threshold,'edges':edges,'quadrant':quadrant,'matched':matched,'generator':generator})
                all_metrics.append(metrics(out,ids[d:d+1],info,baseline=baseline))
            save_npz(dest/f'quadrant-{quadrant}-matched-{int(matched)}.npz',**{k:np.concatenate([a[k] for a in all_metrics]) for k in all_metrics[0]})
            log(model=spec['id'],phase='quadrant',quadrant=quadrant,matched=matched)
    # Content-offset diagnostic: same 256-token multiset, a fixed nontrivial cyclic shift.
    for d in range(64,128):
        shifted=ids[d:d+1].roll(73,dims=1)
        _,cap=model.forward(shifted,capture=True)
        save_npz(dest/f'offset-{d:03d}.npz',ids=cpu(shifted).astype(np.int64),product=cap['product'],attention=cap['attention'])
    induction=[];shuffled=[];iid=[];sids=[]
    special=set(model.c.get(k) for k in ['bos_token_id','eos_token_id','pad_token_id'])
    pool=np.array([i for i in range(model.vocab) if i not in special])
    for d in range(128):
        seq=rng.choice(pool,32,replace=False);random_prefix=rng.permutation(seq)
        repeat=np.concatenate([seq,seq]);negative=np.concatenate([random_prefix,seq])
        repeat_t=torch.tensor(repeat[None],device='cuda');negative_t=torch.tensor(negative[None],device='cuda')
        out,cap=model.forward(repeat_t,capture=True);outn,capn=model.forward(negative_t,capture=True)
        induction.append(cap['induction']);shuffled.append(capn['induction']);iid.append(repeat);sids.append(negative)
    inds=np.concatenate(induction);shuf=np.concatenate(shuffled)
    candidate=np.unravel_index((inds[:64]-shuf[:64]).mean(0).argmax(),inds.shape[1:])
    natural_lag=np.mean([np.load(dest/f'natural-{d:03d}.npz')['attention'][0,:,:,1]-np.load(dest/f'natural-{d:03d}.npz')['attention'][0,:,:,2] for d in range(64)],axis=0)
    prev=np.unravel_index(natural_lag.argmax(),natural_lag.shape)
    units.update(induction_head=list(map(int,candidate)),previous_token_head=list(map(int,prev)))
    write_json(dest/'units.json',units)
    save_npz(dest/'induction-inputs.npz',ids=np.array(iid),shuffled_ids=np.array(sids),prefix_match=inds,shuffled_prefix_match=shuf)
    for label,head in [('induction',candidate),('previous',prev)]:
        for comparator in ['candidate','random']:
            layer,unit=map(int,head)
            if comparator=='random':unit=(unit+1)%model.heads
            records=[]
            for d in range(64,128):
                tok=torch.tensor(iid[d][None],device='cuda')
                base,bi=model.forward(tok);out,oi=model.forward(tok,intervention={'type':'head','layer':layer,'unit':unit,'dose':0.})
                neg,ni=model.forward(torch.tensor(sids[d][None],device='cuda'))
                a=metrics(base,tok,bi);b=metrics(out,tok,oi,baseline=base)
                a.update({'ablated_'+k:v for k,v in b.items()})
                # Both sequences have the identical second half and therefore same copying targets.
                a['shuffled_nll']=metrics(neg,torch.tensor(sids[d][None],device='cuda'),ni)['nll']
                records.append(a)
            save_npz(dest/f'head-{label}-{comparator}.npz',**{k:np.concatenate([a[k] for a in records]) for k in records[0]})
    write_json(dest/'completion.json',{'status':'scout_complete','seconds':time.time()-start,'model':spec,
        'natural_documents':len(chosen),'sampled_neurons_per_layer':len(model.selected[0]),
        'precision':'FP32, no TF32','scientific_positive_controls':'not established','score_status':'unscored_scout'})
    log(model=spec['id'],phase='complete',seconds=time.time()-start)
    del model;gc.collect();torch.cuda.empty_cache()


def main():
    if not torch.cuda.is_available():raise RuntimeError('This experiment requires a CUDA device')
    torch.set_grad_enabled(False);torch.manual_seed(SEED);np.random.seed(SEED)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    OUT.mkdir(exist_ok=True);write_json(OUT/'protocol.json',PROTOCOL)
    write_json(OUT/'environment.json',{'python':platform.python_version(),'torch':torch.__version__,
        'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(),'seed':SEED,'tf32':False,
        'nvidia_smi':subprocess.check_output(['nvidia-smi'],text=True),
        'source_hashes':{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in Path('scripts').glob('*.py')}})
    docs=articles()
    models=[m for m in json.loads(Path('data/eval-plan.json').read_text())['models'] if m['rank'] in PROTOCOL['model_ranks']]
    failures=[]
    for spec in models:
        try:evaluate(spec,docs)
        except Exception as e:
            failures.append({'model':spec['id'],'error':type(e).__name__,'detail':str(e),'traceback':traceback.format_exc()})
            log(model=spec['id'],phase='failed',error=type(e).__name__,detail=str(e))
            gc.collect();torch.cuda.empty_cache()
    write_json(OUT/'failures.json',failures)
    log(phase='finished',failures=len(failures))


if __name__=='__main__':main()
