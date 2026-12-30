"""Run only following both exact bare gates. Borrow tensors for one stream."""
import json
from pathlib import Path
import torch as t
from check02 import raw
from windows02 import thin

def setup(tr,root,start,mode):
    spec=json.loads(Path('controls02.json').read_text())
    units=t.tensor(spec['units'],device='cuda')
    panel=raw(Path('slice.bin').read_bytes()[:393216]).view(t.int16).long().bitwise_and(65535).view(96,2048)
    selected={k for group in ('target','quiet','random') for end in spec[group] for k in range(end-15,end+1)}
    block=tr.model.transformer.blocks[1]
    def measure(x):
        rows=[]
        def hook(module,args,y):
            up,gate=args[0].chunk(2,-1)
            prod=y.index_select(-1,units).float()
            g=t.nn.functional.silu(gate.index_select(-1,units)).float()
            u=up.index_select(-1,units).float()
            norm=block.ff_out.weight.index_select(1,units).float().norm(dim=0)
            rows.append(t.stack([prod.mean((0,1)),(prod>0).float().mean((0,1)),
                                 g.mean((0,1)),u.mean((0,1)),prod.abs().mean((0,1))*norm]))
        h=block.act.register_forward_hook(hook)
        try:
            with t.autocast('cuda',dtype=t.bfloat16):
                for mb in x.chunk(2):
                    tr.model(input_ids=mb,last_logits_only=True)
        finally:
            h.remove()
        assert len(rows)==2
        return t.stack(rows).mean(0)
    fixed=[]
    def callback(v):
        if v.phase in ('anchor','post_update'):
            w=v.weight_step
            assert w==start+len(fixed)
            fixed.append(measure(panel))
            entry={'state':v.state_id,'phase':v.phase,'panel':'packed-B8001-v1',
                   'units':spec['units'],'fixed':fixed[-1].tolist(),'cross':{}}
            for b in sorted({i for k in (w,w+1) if k in selected for i in (k,k+1)}):
                with open('tokens.bin','rb') as f:
                    f.seek((b-1)*393216)
                    x=raw(f.read(393216)).view(t.int16).long().bitwise_and(65535).view(96,2048)
                entry['cross'][b]=measure(x).tolist()
            with (root/'responses.jsonl').open('a') as f:
                print(json.dumps(entry,allow_nan=False),file=f)
        else:
            p=next(v.model.parameters())
            x=p.grad if v.phase=='post_backward' else p
            with (root/'views.jsonl').open('a') as f:
                print(json.dumps([v.state_id,v.update,v.phase,x.flatten()[:16].tolist()]),file=f)
        return t.cuda.current_stream().record_event()
    def finish():
        if start==2500 and len(fixed)==751:
            a=t.stack(fixed)
            result=thin(a[:,0],a[:,1])
            for row in result.values():
                first=t.tensor([e['on'][0] if e['on'] else [-1,-1] for e in row['events']],device='cuda')
                lo,hi=first.T
                valid=(lo[:,None]>=0)&(lo[None,:]>=0)
                row['first_before']=t.where(valid,(hi[:,None]<lo[None,:]).int(),-1).tolist()
            (root/'thin.json').write_text(json.dumps(result))
    return [callback],finish
