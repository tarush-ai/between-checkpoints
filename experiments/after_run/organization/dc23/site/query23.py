"""Post-freeze query on positive discovery records only. No raw examples returned."""
import os,mmap,time,json,hashlib,torch as t
from metrics18 import T,summary
from format19 import view
from wire23 import fields,OBS
from select23 import load
def seal(b):return hashlib.sha256(b).hexdigest()
def tick():
    t.cuda.synchronize()
    return time.perf_counter()
def run(item,grant):
    start=time.perf_counter()
    docs=load({k:grant[k] for k in item['sources']})
    f,pin=grant['mask']
    mask=os.pread(f,os.fstat(f).st_size,0)
    assert seal(mask)==pin
    available=t.tensor(json.loads(mask),device='cuda',dtype=t.bool).flatten()
    ids=available.nonzero().flatten()
    assert len(ids)==23521 and available.numel()==24576
    seed=int(item['terminal'][:8],16)
    ix=ids[t.randperm(len(ids),generator=t.Generator(device='cuda').manual_seed(seed),device='cuda')[:2048]]
    assert ix.unique().numel()==2048 and available[ix].all()
    offsets=442424+96*24576+t.arange(64,device='cuda')[:,None]*24576+ix[None,:]
    split=OBS//4096*4096
    result=[];seen={};modes=['direct','prime','warm']
    def query(A):
        winner=A.abs().argmax(1)
        signs=A.signbit()
        return winner,signs,(winner[1:]!=winner[:-1]).sum(),(signs[1:]!=signs[:-1]).sum()
    def control(B):
        r=B.abs().argsort(dim=1,stable=True,descending=True)[:,0]
        u=B.view(t.int32)<0
        changes=(r.diff(dim=0)!=0).sum()
        swaps=t.logical_xor(u[1:],u[:-1]).sum()
        return r,u,changes,swaps
    # Warm both CUDA code paths on non-model data.
    tmp=t.zeros(8,64,2048,device='cuda')
    assert all(t.equal(x,y) for x,y in zip(query(tmp),control(tmp)))
    setup=tick()-start
    with mmap.mmap(-1,OBS) as buf:
        for key,doc in sorted(docs.items()):
            parent=doc['item']['parent']
            for mode in modes:
                values=[];independent=[];read_s=0.;check_s=0.
                started=tick()
                for r in doc['packets']['rows']:
                    k=r['k']
                    direct,h=grant[key+'/direct/'+str(k)]
                    normal,h2=grant[key+'/buffer/'+str(k)]
                    assert h==h2==r['digest']
                    x=time.perf_counter()
                    if mode=='direct':
                        assert os.preadv(direct,[memoryview(buf)[:split]],0)==split
                        assert os.preadv(normal,[memoryview(buf)[split:]],split)==OBS-split
                    else:assert os.preadv(normal,[buf],0)==OBS
                    y=time.perf_counter()
                    assert seal(buf)==h
                    read_s+=y-x;check_s+=time.perf_counter()-y
                    raw=t.frombuffer(buf,dtype=t.uint8).cuda()
                    field=view(raw,fields(k)['N'])
                    assert not field.view(t.int32).flatten(1)[:,~available].any()
                    values.append(field.flatten(1).index_select(1,ix))
                    independent.append(raw)
                    del field
                A=t.stack(values)
                assert A.isfinite().all()
                ans=query(A)
                mid=tick()
                B=t.stack([span.view(t.float32)[offsets] for span in independent])
                assert t.equal(B.view(t.int32),A.view(t.int32))
                check=control(B)
                assert all(t.equal(x,y) for x,y in zip(ans,check))
                if parent not in seen:seen[parent]=A
                assert t.equal(A.view(t.int32),seen[parent].view(t.int32))
                entry=dict(source=key,parent=parent,cache=mode,bytes=OBS*8,direct_bytes=split*8 if mode=='direct' else 0,
                    read_s=read_s,hash_s=check_s,primary_s=mid-started,independent_s=tick()-mid,words=A.numel(),word_errors=0,
                    roster_switches=int(ans[2]),sign_flips=int(ans[3]),roster_pairs=7*2048,sign_pairs=7*64*2048)
                result.append(entry)
    assert len(seen)==3 and len(result)==36
    totals={}
    for m in modes:
        rows=[r for r in result if r['cache']==m]
        assert len(rows)==12
        totals[m]={k:summary(T([r[k] for r in rows])) for k in ['read_s','hash_s','primary_s','independent_s','bytes','direct_bytes','words','word_errors']}
    return dict(term=item['terminal'],seed=seed,n=len(ix),eligible=len(ids),mask=pin,bank=seal(ix.cpu().numpy().tobytes()),
        setup_s=setup,trials=result,totals=totals,agreed=True,missing='UNKNOWN: unmeasured finite edits require an authorized replay')
