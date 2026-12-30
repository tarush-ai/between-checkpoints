"""Record-layout benchmark, including build, integrity and persistence on the same host."""
import os,hashlib,mmap,time,json
from pathlib import Path
import torch as t
from metrics18 import T
from wire23 import fields,OBS
from io19 import put,canon,reopen
from select23 import load
def clock():
    t.cuda.synchronize()
    return time.perf_counter()
def sha(b):return hashlib.sha256(b).hexdigest()
def read(fd,n,off=0):
    b=os.pread(fd,n,off)
    assert len(b)==n
    return b
def check(grant,tag):
    fd,h=grant[tag]
    b=read(fd,os.fstat(fd).st_size)
    assert sha(b)==h
    return b
def direct(fd,normal,n,off):
    # Minimize the direct middle. Ordinary reads are limited to boundary fragments.
    start=(off+4095)//4096*4096;end=(off+n)//4096*4096
    prefix=read(normal,start-off,off);suffix=read(normal,off+n-end,end)
    with mmap.mmap(-1,end-start) as m:
        assert os.preadv(fd,[m],start)==end-start
        return prefix+m[:]+suffix,end-start
def operand(grant,tag,n,off,raw,h,count):
    fd=grant[tag][0]
    if raw:
        b,size=direct(grant['direct-'+tag][0],fd,n,off)
        count[1]+=size
    else:b=read(fd,n,off)
    count[0]+=len(b)
    assert sha(b)==h
    return t.frombuffer(bytearray(b),dtype=t.float32).cuda()
def bank(item,grant):
    docs=load({k:grant[k] for k in item['sources'] if '-native.' in k})
    rows=[]
    for key,v in docs.items():
        c=v['item']
        if c['arm']!='D' or c['observer']!='p2' or c['tag']!='service':continue
        for p in v['packets']['rows']:
            tag=key+'/packet/'+str(p['k'])
            assert grant[tag][1]==p['digest']
            rows.append((p['k'],tag,p['digest']))
    rows.sort()
    assert [r[0] for r in rows]==[k+i for k in (5520,24960) for i in range(1,5)]
    valid=t.tensor(json.loads(check(grant,'availability')),device='cuda',dtype=t.bool).flatten()
    allowed=valid.nonzero().flatten()
    assert len(allowed)==23521
    ix=allowed[t.randperm(len(allowed),generator=t.Generator(device='cuda').manual_seed(2408),device='cuda')[:8192]]
    assert valid[ix].all()
    return rows,ix
def frame(raw,ix):
    return raw.reshape(8,64,24576).index_select(2,ix).permute(2,0,1).reshape(8192,2,4,64).contiguous()
def query(x,k):
    v=x.double()
    if k==1:return v.signbit().sum((2,3))
    if k==2:return v.signbit().diff(dim=2).sum((2,3))
    if k==3:return v.sum((2,3))
    if k==4:return v.amax((2,3))
    if k==5:return v.amin((2,3))
    if k==6:return (v.amax(2)-v.amin(2)).amax(2)
    if k==7:return (v.abs().argmax(3).diff(dim=2)!=0).sum(2)
    if k==8:return (v[:,:,3]-v[:,:,0]).abs().amax(2)
    if k==9:return v.diff(dim=2).abs().sum((2,3))
    raise ValueError()
def oracle(x,k):
    # Independent time slices. Retain double accumulators and the same reduction
    # axes so that non-associative sums do not depend on device launch order.
    z=x.double()
    a,b,c,d=z.unbind(2)
    def negative(v):return v.view(t.int64)<0
    if k==1:return negative(z).long().sum(3).sum(2)
    if k==2:return (negative(z[:,:,:-1])!=negative(z[:,:,1:])).sum(3).sum(2)
    if k==3:return t.sum(z,(2,3),dtype=t.float64)
    if k==4:return z.max(3).values.max(2).values
    if k==5:return z.min(3).values.min(2).values
    if k==6:return (z.max(2).values-z.min(2).values).max(2).values
    if k==7:
        sites=z.abs().max(3).indices
        return (sites[:,:,1:]!=sites[:,:,:-1]).long().sum(2)
    if k==8:return (a-d).abs().max(2).values
    if k==9:return t.stack([(b-a).abs(),(c-b).abs(),(d-c).abs()],2).sum((2,3))
    raise ValueError()
def build(rows,ix):
    spec=fields(5521)['N']
    assert spec['offset']==4*(442424+96*24576)
    return dict(times=[r[0] for r in rows],offset=spec['offset'],length=spec['bytes'],addresses=ix.tolist(),
                shape=[8192,2,4,64],wire='float32',sources=[r[2] for r in rows])
def run(item,grant,last=None):
    rows,ix=bank(item,grant)
    f=fields(5521)['N']
    offset=f['offset'];size=f['bytes']
    common=build(rows,ix)
    source=[v[1] for v in rows]
    def opened(path):
        f=os.open(path,os.O_NOFOLLOW|os.O_RDONLY)
        a=os.open(path,os.O_NOFOLLOW|os.O_RDONLY|os.O_DIRECT)
        return f,a
    query(t.zeros(8192,2,4,64,device='cuda'),1);clock()
    outputs=[]
    if last is None:
        start=clock()
        packet=[];ranges=[]
        for tag in source:
            buf,n=direct(grant['direct-'+tag][0],grant[tag][0],OBS,0)
            assert sha(buf)==grant[tag][1]
            by=buf[offset:offset+size]
            a=t.frombuffer(bytearray(by),dtype=t.float32).cuda()
            packet.append(a)
        stacked=t.stack(packet)
        chosen=frame(stacked,ix)
        assert chosen.isfinite().all()
        # Independent coordinate decoder, no permute or staged-axis conversion.
        indices=ix[:,None]+24576*t.arange(64,device='cuda')
        assert all(t.equal(a[indices].view(t.int32),chosen[:,j//4,j%4].view(t.int32)) for j,a in enumerate(packet))
        data=memoryview(chosen.cpu().numpy()).cast('B')
        digest=sha(data)
        put('natural.idx',data)
        doc=canon(dict(common,file=digest));pin=sha(doc)
        put('natural.json',doc)
        reopen('natural.idx',digest);reopen('natural.json',pin)
        cost=clock()-start
        index_bytes=len(data);meta_bytes=len(doc)
        f0,f1=opened('natural.idx')
        grant['index']=[f0,digest];grant['direct-index']=[f1,digest]
        grant['manifest']=[os.open('natural.json',os.O_RDONLY),pin]
        # Give the range and RAM alternatives a single shared authenticated construction pass.
        a=clock();cached=[]
        for tag in source:
            b=check(grant,tag)[offset:offset+size]
            ranges.append(sha(b))
            cached.append(t.frombuffer(bytearray(b),dtype=t.float32).cuda())
        resident=t.stack(cached)
        rmap=canon(dict(steps=common['times'],digests=ranges,offset=offset,size=size,source=common['sources']))
        put('range.json',rmap);rpin=sha(rmap);reopen('range.json',rpin)
        rival=clock()-a
        extra=dict(file=digest,manifest=pin,range_map=rpin,range_bytes=len(rmap),build_s=cost,build_read=8*OBS,
             build_direct=8*n,range_build_s=rival,range_read=8*OBS,bytes=index_bytes,meta_bytes=meta_bytes,
             step_cache_bytes=resident.numel()*4,ranges=ranges)
        ks=list(range(1,10))
    else:
        prev=last[0];ranges=prev['ranges']
        assert json.loads(check(grant,'rangemap'))['digests']==ranges
        index_bytes=prev['bytes'];meta_bytes=prev['meta_bytes']
        resident=t.stack([t.frombuffer(bytearray(check(grant,tag)[offset:offset+size]),dtype=t.float32).cuda() for tag in source])
        chosen=frame(resident,ix);ks=[10];extra={}
    for k in ks:
        fn=(lambda z:query(z,k)) if k!=10 else last[1]
        ans=[];elapsed={};traffic={}
        order=['step','index','range','resident']
        if k%2==0:order=order[::-1]
        for mode in order:
            traffic[mode]=count=[0,0]
            start=clock()
            if mode=='index':
                meta=json.loads(check(grant,'manifest'))
                assert meta==dict(common,file=grant['index'][1])
                count[0]+=meta_bytes
                x=operand(grant,'index',index_bytes,0,k==1,meta['file'],count).view(meta['shape'])
            elif mode=='resident':
                x=frame(resident,ix)
            else:
                chunks=[]
                for i,tag in enumerate(source):
                    if mode=='step':
                        z=operand(grant,tag,OBS,0,k==1,grant[tag][1],count)
                        z=z[offset//4:(offset+size)//4]
                    else:z=operand(grant,tag,size,offset,k==1,ranges[i],count)
                    chunks.append(z)
                x=frame(t.stack(chunks),ix)
            a=fn(x)
            elapsed[mode]=clock()-start
            assert t.equal(x.view(t.int32),chosen.view(t.int32))
            ans.append(a)
        assert all(t.equal(a,ans[0]) for a in ans)
        ref=oracle(chosen,k) if k!=10 else last[2](chosen)
        assert t.equal(ref,ans[0])
        outputs.append(dict(query=k,order=order,seconds=elapsed,bytes=traffic,errors=0,oracle=True,
            result=sha(memoryview(ans[0].contiguous().cpu().numpy()))))
    return dict(tests=outputs,**extra)
