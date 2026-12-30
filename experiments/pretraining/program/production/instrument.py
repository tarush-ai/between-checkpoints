"""CUDA only. Inherits padded.py and oracle.py algebra. No synthetic admission."""
import io,json,tarfile
from pathlib import Path
import torch as t
import torch.nn.functional as fn
import oracle,screen,live
from observe01 import normalized
from production import summary
from custody import require,package,PINS,check
from v3 import canonical,sha

def equal(a,b):
    return a.shape==b.shape and a.dtype==b.dtype and t.equal(a.contiguous().reshape(-1).view(t.uint8),b.contiguous().reshape(-1).view(t.uint8))

def compare(a,b):
    if t.is_tensor(a): require(equal(a,b),'tensor witness')
    elif isinstance(a,dict):
        require(a.keys()==b.keys(),'witness identity')
        for n in a: compare(a[n],b[n])
    elif isinstance(a,(tuple,list)):
        require(len(a)==len(b),'witness count')
        for u,v in zip(a,b): compare(u,v)
    else: require(a==b,'witness value')

def load(root,inputs):
    import grouping,binding,cross,panel,rq52_s4
    from public_bpe import Encoder
    require(__debug__ and t.cuda.device_count()==1 and t.cuda.get_device_name()=='NVIDIA H100 NVL','device')
    for name in ('result.json','package.json'): check(root/name,PINS[name])
    check(Path('public.json'),PINS['public.json'])
    check(Path('production.py'),PINS['production.py'])
    check(Path('range-proof.json'),'2e3341505bc4aa66d1f1a83c8d512648d9a004376882aa316951c6ef31c0dbd3')
    spec=json.loads(Path('inputs.json').read_bytes())
    proof=json.loads(Path('range-proof.json').read_bytes())
    require(panel.ranges(spec)=={n:tuple(v[:2]) for n,v in proof.items()} and len(proof)==25,'ranges')
    for name,(_,size,h) in proof.items():
        check(inputs/name,h)
        require((inputs/name).stat().st_size==size,'length')
    for name in ('tokenizer.json','vocab.json'): check(inputs/name,spec['known_files'][name][1])
    def get(n):
        buf=(root/(n+'.pt')).read_bytes()
        require(sha(buf)==json.loads((root/'package.json').read_bytes())['hashes'][n+'.pt'],'package')
        require(sha(buf)==json.loads((root/'result.json').read_bytes())['files'][n],'tensor source')
        return t.load(io.BytesIO(buf),map_location='cuda',weights_only=True)
    z=get('short_batches')['X32sites']
    d=get('deployment')
    regenerated=grouping.materialize(inputs,spec)
    compare(regenerated,get('sealed'))
    for key in ('panel','core','version','units','windows'): compare(regenerated[key],d[key])
    compare(regenerated['source']['monitor'],d['monitor'])
    compare(cross.deployment(d['panel'],binding.core(Encoder(inputs),0),'X32sites'),z)
    require(z['ends'].eq(t.tensor([21,25,30,31],device='cuda')).all() and z['layout']=='X32sites','B ends')
    monitor=d['monitor']
    compare(monitor['N'][:64],z['ids'][:64])
    compare(monitor['weight'],z['weight'])
    source=monitor['source'][:64]
    with open('tokens.bin','rb') as stream:
        records=[]
        for end in source[:,0].tolist():
            stream.seek(2*(end-31))
            records.append(stream.read(66))
    raw=t.frombuffer(bytearray(b''.join(records)),dtype=t.int16).cuda().long().reshape(64,33)&65535
    compare(raw[:,:32],z['ids'][:64])
    compare(raw[:,32],source[:,-1])
    require((raw[:,32]<50280).all() and t.unique(source[:,0]).numel()==64,'successors')
    excluded=json.loads(Path('design.json').read_bytes())['units']
    require(len(set(excluded))==len(excluded)==26,'B1 exclusions')
    def perm(seed): return t.randperm(1536,device='cuda',generator=t.Generator(device='cuda').manual_seed(seed))
    first=perm(61981204)
    draws=t.stack([first[~t.isin(first,t.tensor(excluded,device='cuda'))][0],perm(61981205)[0]])
    def pin(x): return sha(x.contiguous().view(t.uint8).cpu().numpy().tobytes())
    witness=dict(scope='fixed-only',population=False,O=False,receipt=PINS['result.json'],
                 panel=rq52_s4.attest(z,d['core'],'one'),addresses=pin(source),labels=pin(raw[:,32]),
                 units=pin(d['units']),edits=draws.tolist(),seeds=[61981204,61981205],denominator=[1510,1536])
    return z,d['core'],raw[:,32],witness

HEADS=((),((9,0),),((8,5),),((9,2),),((8,5),(9,0)),((8,0),))
def block(w,i,x,heads,edit):
    def W(n): return w[f'blocks.{i}.{n}.weight']
    q,k,v=[a.view(248,37,12,32).transpose(1,2) for a in fn.linear(oracle.rms(x)*W('attn_norm'),W('att_proj')).chunk(3,-1)]
    q,k=oracle.rope(q),oracle.rope(k)
    z=fn.scaled_dot_product_attention(q,k,v,is_causal=True)
    for layer,head in heads:
        if i==layer: z[192:224,head,36,:]=0
    h=x+fn.linear(z.transpose(1,2).contiguous().view(248,37,384),W('attn_out'))
    up,gate=fn.linear(oracle.rms(h)*W('ff_norm'),W('ff_proj')).chunk(2,-1)
    product=fn.silu(gate)*up
    if edit and edit[0]==i: product[:64,edit[2]:32,edit[1]]=0
    return h+fn.linear(product,W('ff_out')),product,q,k

class Panel:
    def __init__(self,tr,material):
        self.tr=tr
        self.z,self.core,self.target,self.witness=material
        live.verify(self.z,normalized(dict(tr.model.named_parameters())))
        a,b=self.witness['edits']
        self.edits=(None,(1,1430,31),(1,396,31),(1,1430,0),(1,a,31),(7,b,31))
        self.ids=t.zeros((248,37),dtype=t.long,device='cuda')
        self.valid=t.zeros_like(self.ids,dtype=t.bool)
        for sl,x in [(slice(192),self.z['ids']),(slice(192,224),self.core['copy']['ids']),(slice(224,248),self.core['natural']['ids'])]:
            self.ids[sl,:x.size(1)]=x
            self.valid[sl,:x.size(1)]=True
        require(self.valid.sum()==8192,'padding')
        self.rows=t.arange(192,device='cuda')

    @t.no_grad()
    def forward(self,arm=0,copy=True,natural=True,perturb=False,no_op=False):
        require(not t.is_autocast_enabled() and not t.backends.cuda.matmul.allow_tf32,'precision')
        w=normalized(dict(self.tr.model.named_parameters()))
        z=self.z
        x=w['wte.weight'][self.ids.masked_fill(~self.valid,253) if perturb else self.ids]
        rows,sites,ca,ctx,edges,be=[],[],[],[],[],[]
        for i in range(16):
            if arm or no_op:
                x,a,q,k=block(w,i,x,HEADS[arm] if copy else (),self.edits[arm] if natural else None)
            else:
                x,a,_,q,k,_,_=oracle.block(w,i,x,record=True)
            if arm: continue
            rows.append(a[:192,31].clone())
            sites.append(a[z['b_ix'][:,None],z['ends']])
            ca.append(a[192:224].clone())
            ctx.append(a[224:,:36].contiguous())
            def edge(sl,pos):
                return ((q[sl,:,pos:pos+1]*k[sl,:,:pos+1]).sum(-1)/(32**.5)).softmax(-1)
            edges.append(edge(slice(192,224),36)[...,13])
            be.append(edge(slice(128,160),31)[...,[21,25]])
        def norm(x): return oracle.rms(x)*w['ln_f.weight']
        h=norm(x[self.rows,z['q']])
        ch=norm(x[192:224,36])
        def margin(name,r):
            p=self.core[name]
            return (r*(w['ff_out.weight'][p['target']]-w['ff_out.weight'][p['foil']])).sum(-1)
        logp=fn.linear(h[:64],w['ff_out.weight']).log_softmax(-1)
        cm=margin('copy',ch)
        if arm: return cm,logp,x[self.valid]
        nh=norm(x[224:,35])
        values=t.stack(rows,1)
        base=dict(N=values[:64],D=values[64:],C=t.stack([a[:,36] for a in ca],1),
                  edges=t.stack(edges,1),Bedge=t.stack(be,1),stats=screen.stats(values[:64],z['weight']),
                  scores=screen.scores(w,h[64:],z['options']),H=t.cat((h,ch,nh,norm(x[64:128,31]))))
        live.extend_sites(base,z,t.stack(sites,2))
        old=[]
        for layers,m in [(ca,cm),(ctx,margin('natural',nh))]:
            for side in t.stack(layers).chunk(2,1):
                old.append(summary(side.flatten(1,2).transpose(0,1)).flatten())
            old.append(m)
        base['legacy']=t.cat(old)
        return base,cm,logp,x[self.valid] if no_op or perturb else x

    @t.no_grad()
    def acquire(self,mode,audit=False,mark=lambda name:None):
        require(mode in ('P3','P5'),'mode')
        rng=t.cuda.get_rng_state()
        base,cm,clean,x=self.forward()
        mark('clean')
        if audit:
            for opt in ({},{'perturb':True},{'no_op':True}):
                test,m,p,y=self.forward(**opt)
                compare((test,m,p),(base,cm,clean))
                compare(y if opt else y[self.valid],x[self.valid])
        def take(log): return log.gather(1,self.target[:,None]).flatten()
        base['natural']=take(clean)
        base['copy_edit']=cm.new_zeros(5,32)
        base['natural_edit']=cm.new_zeros(5,64,2)
        for i in range(1,int(mode[1])+1):
            m,p,y=self.forward(i)
            tv=(clean.exp()-p.exp()).abs().sum(-1)*.5
            base['copy_edit'][i-1]=m
            base['natural_edit'][i-1]=t.stack((take(p),tv),1)
            mark('edit'+str(i))
            if audit:
                mc,pc,yc=self.forward(i,natural=False)
                mn,pn,yn=self.forward(i,copy=False)
                compare((mc,pn,pc,mn),(m,p,clean,cm))
                ref=x[self.valid]
                for sl in (slice(0,2048),slice(2048,6144),slice(6144,7328),slice(7328,None)):
                    compare(y[sl],(yn if sl.start==0 else yc if sl.start==6144 else ref)[sl])
                    if sl.start!=0: compare(yn[sl],ref[sl])
                    if sl.start!=6144: compare(yc[sl],ref[sl])
        require(t.equal(rng.cuda(),t.cuda.get_rng_state().cuda()),'fixed RNG')
        return base
