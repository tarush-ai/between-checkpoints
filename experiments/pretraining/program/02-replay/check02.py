import json,pickle,torch as t,cupy as cp
from pathlib import Path
src=Path('digest02.cu').read_text()
tree,sha=[cp.RawKernel(src,k) for k in ('tree','sha')]
def raw(b):return t.frombuffer(bytearray(b),dtype=t.uint8).cuda()
def digest(x):
    h=x.detach().cuda().contiguous().reshape(-1).view(t.uint8)
    assert h.numel()
    parent=0
    with cp.cuda.ExternalStream(t.cuda.current_stream().cuda_stream):
        while True:
            size=64 if parent else 1024
            count=(h.numel()+size-1)//size
            y=t.empty(count*32,dtype=t.uint8,device='cuda')
            tree(((count+127)//128,),(128,),(cp.asarray(h),cp.asarray(y),cp.int32(h.numel()),cp.int32(parent)))
            if count==1:return y
            h=y
            parent=1
def rng_hash(v):
    if t.is_tensor(v):return digest(v)
    x=raw(pickle.dumps(v))
    y=t.empty(32,dtype=t.uint8,device='cuda')
    with cp.cuda.ExternalStream(t.cuda.current_stream().cuda_stream):
        sha((1,),(1,),(cp.asarray(x),cp.asarray(y),cp.int32(len(x))))
    return y
def batch(step):
    with open('tokens.bin','rb') as f:
        f.seek((step-1)*393216)
        ids=(raw(f.read(393216)).view(t.int16).long() & 65535).view(96,2048)
    valid=t.ones(96,device='cuda',dtype=t.bool)
    for p in range(1,14):
        dif=(ids[:,p:]!=ids[:,:-p]).int()
        accum=t.nn.functional.pad(dif.cumsum(1),(1,0))
        valid &= (accum[:,31*p:]!=accum[:,:-31*p]).all(1)
    return dict(input_ids=ids,instance_mask=valid)
def fields(tr,b=None):
    sd=tr.optim.state_dict()
    parts={f'weights/{k}':digest(v) for k,v in tr.model.named_parameters()}
    for i,item in sd['state'].items():
        for k,x in item.items():parts[f'moments/{i}/{k}']=digest(x)
    for k,v in tr.trainer_state_dict()['rng'].items():parts['rng/'+k]=rng_hash(v)
    if b is not None:parts.update(input=digest(b['input_ids']),mask=digest(b['instance_mask']))
    return parts
class Mismatch(Exception):pass
def check(step,parts,row):
    expected=[]
    for name in parts:
        value=row
        for k in name.split('/'):value=value[k]
        expected.append(bytes.fromhex(value))
    a=t.stack(list(parts.values()))
    ref=raw(b''.join(expected)).view_as(a)
    diff=(a!=ref).any(1).nonzero()
    if len(diff):
        i=int(diff[0,0])
        raise Mismatch(step,list(parts)[i],bytes(a[i].tolist()).hex(),bytes(ref[i].tolist()).hex(),
            [list(parts)[j] for j in diff.flatten().tolist()])
def equal(step,key,a,b):
    if not t.is_tensor(a):
        a,b=[raw(json.dumps(x,sort_keys=True,allow_nan=False).encode()) for x in (a,b)]
    a,b=a.cuda(),b.cuda()
    if a.shape!=b.shape or a.dtype!=b.dtype:raise Mismatch(step,key,'layout')
    d=(a.reshape(-1).view(t.uint8)!=b.reshape(-1).view(t.uint8)).reshape(-1,a.element_size()).any(1)
    if bool(d.any()):
        raise Mismatch(step,key,int(d.sum()),float((a.double()-b.double()).abs().max()),d.reshape(a.shape).nonzero()[:16].tolist())
def verify(tr,row,b=None,loss=None):
    step=tr.global_step
    parts=fields(tr,b)
    check(step,parts,row)
    sd=tr.optim.state_dict()
    for k,v in dict(step=step,cursor=tr.global_train_examples_seen_this_epoch,tokens=tr.global_train_tokens_seen,groups=sd['param_groups']).items():
        equal(step,k,v,row[k])
    if loss is not None:equal(step,'loss',loss,row['loss'])
    assert len(parts)==sum(len(row[k]) for k in ('weights','rng'))+sum(map(len,row['moments'].values()))+2*int(b is not None)
def native(tr,step):
    root=Path(f'step{step}-unsharded')
    def load(name):return t.load(root/(name+'.pt'),map_location='cpu')
    weights=load('model')
    for k,v in tr.model.named_parameters():equal(step,k,v,weights[k])
    opt=load('optim')
    sd=tr.optim.state_dict()
    equal(step,'param_groups',sd['param_groups'],opt['param_groups'])
    for i,item in sd['state'].items():
        for k,x in item.items():equal(step,f'{i}/{k}',x,opt['state'][i][k])
    state=load('train')
    for k,x in tr.trainer_state_dict().items():
        if 'checkpoints' in k:continue
        if k=='rng':
            for name,value in x.items():equal(step,name,rng_hash(value),rng_hash(state[k][name]))
        else:equal(step,k,x,state[k])
