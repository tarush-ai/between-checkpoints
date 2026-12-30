"""CUDA kernels for the fixed Dolma reference model. Independent edits occupy disjoint rows."""
from common import *
import oracle
import subprocess,threading
from contextlib import contextmanager
def stimuli():
    d=pack('deployment')['core']['copy']
    z=pack('short')['X32sites']
    # Use only the deployed discovery panels (no reads from blind draws).
    return d['ids'].long(),z['ids'][:128].long(),d['target'],d['foil']

class Monitor:
    def __init__(self):
        self.rows=[];self.tag='boot';self.stop=False
        self.p=subprocess.Popen(['nvidia-smi','--query-gpu=utilization.gpu,utilization.memory,memory.used,power.draw,clocks.sm','--format=csv,noheader,nounits','-lms','180'],stdout=subprocess.PIPE,text=True)
        def pump():
            for line in self.p.stdout:
                try:self.rows.append((self.tag,[float(s) for s in line.split(',')]))
                except ValueError:pass
        self.th=threading.Thread(target=pump,daemon=True);self.th.start()
    def finish(self):
        self.p.terminate();self.p.wait();self.th.join()
        result={}
        for tag in sorted({x[0] for x in self.rows}):
            v=t.tensor([x[1] for x in self.rows if x[0]==tag],device=gpu,dtype=t.float64)
            result[tag]=dict(samples=len(v),mean=v.mean(0).tolist(),max=v.amax(0).tolist())
        return result

def layers(w,x,at=0,until=16):
    for i in range(at,until):x=oracle.block(w,i,x)
    return x
def read(w,x):
    return oracle.rms(x[:,-1])*w['ln_f.weight']
def vocabulary(w,x):
    return F.linear(read(w,x),w['ff_out.weight'])
def margin(w,x,margin_w):
    return (read(w,x)*margin_w).sum(-1)
def forward(w,ids):
    return layers(w,w['wte.weight'][ids])
def draw(ids,b,l):
    # Fixed-panel input expansion for timing only, with disjoint sequence positions.
    return ids.repeat((b+len(ids)-1)//len(ids),(l+ids.size(1)-1)//ids.size(1))[:b,:l].contiguous()

def edited(w,i,x,kind,units,donor=None):
    # qkv, MLP and readout operations use the production operator ordering.
    b,l,_=x.shape
    def W(k):return w[f'blocks.{i}.{k}.weight']
    q,k,v=[a.view(b,l,12,32).transpose(1,2) for a in F.linear(oracle.rms(x)*W('attn_norm'),W('att_proj')).chunk(3,-1)]
    z=F.scaled_dot_product_attention(oracle.rope(q),oracle.rope(k),v,is_causal=True)
    rows=t.arange(b,device=gpu)
    if kind=='head':z[rows,units,-1,:]=0
    if kind=='patch':z[rows,units,-1,:]=donor[rows,units,:]
    h=x+F.linear(z.transpose(1,2).contiguous().view(b,l,384),W('attn_out'))
    up,gate=F.linear(oracle.rms(h)*W('ff_norm'),W('ff_proj')).chunk(2,-1)
    product=F.silu(gate)*up
    if kind=='neuron':product[rows,:,units]=0
    if kind=='last':product[rows,-1,units]=0
    if kind=='subset':
        ix=t.tensor(M['allowed'][i][:12],device=gpu)
        product[rows[:,None],-1,ix]=t.where(((units[:,None]>>t.arange(12,device=gpu))&1).bool(),0.,product[rows[:,None],-1,ix])
    y=h+F.linear(product,W('ff_out'))
    if kind=='channel':y[rows,:,units]=0
    return y

def heads(w,i,x):
    def W(n):return w[f'blocks.{i}.{n}.weight']
    b,l,_=x.shape
    q,k,v=[a.view(b,l,12,32).transpose(1,2) for a in F.linear(oracle.rms(x)*W('attn_norm'),W('att_proj')).chunk(3,-1)]
    return F.scaled_dot_product_attention(oracle.rope(q),oracle.rope(k),v,is_causal=True)[:,:,-1,:].clone()

def series(w,ids,i,kind,n,width,reuse,*,output='margin',mw=None,donor_ids=None):
    b=len(ids)
    base=w['wte.weight'][ids]
    if reuse:base=layers(w,base,0,i)
    units=t.arange(n,device=gpu)
    if kind in ('neuron','last'):
        a=t.tensor(M['allowed'][i],device=gpu)
        units=a[units%len(a)]
    elif kind=='channel':units=(units+154)%384
    elif kind=='subset':units=units%4095+1
    else: units=units%12
    mw=w['ff_out.weight'][42]-w['ff_out.weight'][43] if mw is None else mw
    out=[]
    if kind=='patch':
        src=ids.roll(1,0) if donor_ids is None else donor_ids
        if reuse:don= heads(w,i,layers(w,w['wte.weight'][src],0,i))
    for j in range(0,n,width):
        u=units[j:j+width];size=len(u)
        h=base.repeat(size,1,1) if size>1 else base
        if not reuse:h=layers(w,h,0,i)
        donor=None
        if kind=='patch':
            if not reuse:don=heads(w,i,layers(w,w['wte.weight'][src],0,i))
            donor=don.repeat(size,1,1)
        h=edited(w,i,h,kind,u.repeat_interleave(b),donor)
        h=layers(w,h,i+1)
        if output=='margin':y=margin(w,h,mw if mw.ndim==1 else mw.repeat(size,1))
        elif output=='logits':y=vocabulary(w,h)
        else:y=read(w,h)
        out.append(y.reshape(size,b,-1))
    return t.cat(out)

def head_sweep(w,ids,mw,width=12,cache=True):
    x=w['wte.weight'][ids]; vals=[]
    for i in range(16):
        if not cache:
            vals.append(series(w,ids,i,'head',12,1,False,mw=mw))
        else:
            for j in range(0,12,width):
                u=t.arange(j,min(j+width,12),device=gpu)
                h=edited(w,i,x.repeat(len(u),1,1),'head',u.repeat_interleave(len(ids)))
                vals.append(margin(w,layers(w,h,i+1),mw.repeat(len(u),1)).reshape(len(u),len(ids),1))
            x=oracle.block(w,i,x)
    return t.cat(vals).squeeze(-1)

def last_capture(w,ids,focus=5):
    x=w['wte.weight'][ids]
    for i in range(focus):x=oracle.block(w,i,x)
    return x
def delta(w,ids,i,units):
    # Independent recipient deletion through the historical reference function
    out=oracle.block(w,i,layers(w,w['wte.weight'][ids],0,i),unit=units)
    return read(w,layers(w,out,i+1))

def bench(name,fn,reps=5,warmup=1):
    sync();t.cuda.reset_peak_memory_stats()
    start=t.cuda.Event(enable_timing=True);end=t.cuda.Event(enable_timing=True)
    wall=[];events=[]
    for j in range(warmup+reps):
        a=clock();start.record();z=fn();end.record();sync()
        elapsed=clock()-a
        if j==0:first=elapsed
        if j>=warmup:
            wall.append(elapsed);events.append(start.elapsed_time(end)/1000)
        del z
    assert clock()>0
    return dict(label=name,first=first,wall=stats(wall),cuda=stats(events),seconds=wall,
                allocated=t.cuda.max_memory_allocated(),reserved=t.cuda.max_memory_reserved())
def agree(a,b,tol=2e-5):
    assert a.shape==b.shape
    err=float((a-b).abs().max())
    assert err<=tol,('equivalence',err,tol)
    return err

