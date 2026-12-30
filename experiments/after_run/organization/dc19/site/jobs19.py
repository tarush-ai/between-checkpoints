"""Discovery results only. All statistical and fidelity decisions run on CUDA."""
from pathlib import Path
import os,time,json,mmap,errno
import torch as t
from metrics18 import T,summary,ledger
from format19 import view,panel,asbytes,sha,tensor,redact
from io19 import N,canon,put,reopen,Lane
def clock():
    t.cuda.synchronize()
    return time.perf_counter()
def get(f,n=None,start=0):
    if n is None:n=os.fstat(f).st_size-start
    b=os.pread(f,n,start)
    assert len(b)==n
    return b
def load(r):
    b=get(r[1])
    assert sha(b)==r[2]
    return tensor(b)
def execute(cfg):
    docs=json.loads(Path('previous.json').read_bytes())
    if cfg['mode']=='final':
        from rates19 import final
        from report19 import render
        result=final(docs)
        result["view"]=render(result)
        return result
    if cfg['mode']=='summary':
        from rates19 import summary19
        return summary19(docs)
    g=json.loads(Path('files.json').read_bytes())
    fields=g['fields']
    mask=t.tensor(g['mask'],device='cuda',dtype=t.bool).view(16,1536)
    assert mask.sum()==23521 and sum(q['bytes'] for q in fields.values())==N
    access=g['access']
    if cfg['mode']=='verify':
        return verify(access,fields,mask,docs)
    if cfg['mode']=='storage':return storage(access,fields,mask)
    if cfg['mode']=='lookup':return lookup(access,fields,mask,cfg)
    if cfg.get('fixture')=='join':
        from deferred19 import join
        return join(access,fields,mask,cfg,docs)
    if cfg.get('fixture')=='hybrid':
        from hybrid19 import build
        return build(access,fields,mask,cfg)
    if cfg.get('fixture')=='tile':
        from tiles19 import build
        return build(access,fields,mask)
    from policy19 import policy
    return policy(access,fields,mask,cfg,docs)

def verify(access,fields,mask,docs):
    exceptions={}
    checked={}
    start=clock()
    for ref,handles in access.items():
        k0=handles[0][0]
        for k,f,pin,other,old in handles:
            y=load((k,f,pin))
            x=load((k,other,old))
            # Independent slice decoder. Compare bytes only on allowed addresses.
            for n,r in fields.items():
                u,v=view(y,r),view(x,r)
                if n in ('D','scores'):
                    assert (u[96:].view(t.uint8)==0).all()
                    u,v=u[:96],v[:96]
                if n=='H':
                    assert not u[160:192].view(t.int32).any()
                    u,v=[t.cat((z[:160],z[192:])) for z in (u,v)]
                if n=='E' and docs[ref]['arm']=='p3':
                    assert not u[:,~mask].view(t.int32).any()
                    xx,yy=u[:,mask],v[:,mask]
                    assert xx.isfinite().all() and yy.isfinite().all()
                    exceptions.setdefault(ref,[]).append([k,xx.numel(),int((xx.view(t.int32)!=yy.view(t.int32)).sum()),
                        int((xx.sign()!=yy.sign()).sum()),float((xx-yy).abs().max())])
                    continue
                if n=='legacy':
                    a,b=[z[:147456].view(2,16,3,1536).transpose(1,2).contiguous().view(6,16,1536).view(t.int32) for z in (u,v)]
                    assert t.equal(a[:,mask],b[:,mask]) and not a[:,~mask].any()
                    for off in (147456,294944):
                        a,b=[z[off:off+147456].view(-1,16,1536).view(t.int32) for z in (u,v)]
                        assert t.equal(a[:,mask],b[:,mask]) and (a[:,~mask]==0).all()
                    for a,b in [(294912,294944),(442400,442424)]:
                        assert t.equal(u[a:b].view(t.int32),v[a:b].view(t.int32))
                elif r['shape'][-2:]==[16,1536]:
                    a,b=[z.view(-1,16,1536).view(t.int32) for z in (u,v)]
                    assert t.equal(a[:,mask],b[:,mask]) and (a[:,~mask]==0).all(),(n,k)
                else:assert t.equal(u.view(t.uint8),v.view(t.uint8)),(n,k)
            if k%20==0:print('DECODE',ref,k,flush=True)
        checked[ref]=[k0,k,len(handles)]
    return dict(checked=checked,E_v3g=exceptions,seconds=clock()-start)

def storage(access,fields,mask):
    out={}
    def store(name,b):
        put(name,b);digest=sha(b);reopen(name,digest)
        out[name]=digest
    handles=min(access.values(),key=lambda a:a[0][0])
    tic=clock()
    data=[load(r) for r in handles]
    load_s=clock()-tic
    assert len(data)==20
    durations={}
    staged={}
    for depth in (1,2,4):
        # Service replay from actual packet contents, no free retention assumption.
        a=clock()
        lane=Lane(depth,N,depth==1)
        ready=clock()
        for i,z in enumerate(data[:6]):lane.send(z,Path(f'burst{depth}_{i}.extent'),i,handles[i][2])
        result=lane.close()
        for row in result['rows']:
            out[row['file']]=row['digest']
        staged[str(depth)]=dict(setup=ready-a,elapsed=clock()-ready,**result)
    seek=[]
    for layout in ['step','field']:
        begin=clock()
        entries={}
        for first in range(0,len(data),6):
            buf=bytearray()
            block=data[first:first+6]
            name=layout+str(first)+'.extent'
            parts=[(i,n) for i in range(len(block)) for n in fields]
            if layout=='field':parts.sort(key=lambda x:x[1])
            for i,n in parts:
                k=handles[first+i][0]
                spec=fields[n]
                q=asbytes(block[i].narrow(0,spec['offset'],spec['bytes']))
                entries.setdefault(str(k),{})[n]=[name,len(buf),len(q),sha(q)]
                buf.extend(q)
            store(name,buf)
        end=clock()
        record=canon(dict(layout=layout,steps=entries,fields=fields,first=handles[0][0],last=handles[-1][0],
            hashes={str(k):digest for k,_,digest in handles},chunk=6))
        store(layout+'.index',record)
        durations[layout]=dict(content_s=end-begin,index_s=clock()-end,index_bytes=len(record))
    # Reset every four records, zero bitmap plus literal nonzero int32 words.
    # Target the N64 panel, a hard case for lossless coding.
    flags=t.tensor([1,2,4,8,16,32,64,128],dtype=t.int32,device='cuda')
    start=clock()
    sizes=[];actual=0;payload=bytearray();index=[]
    for j,z in enumerate(data):
        x=view(z,fields['N']).flatten().view(t.int32)
        if j%4==0:b=asbytes(x)
        else:
            delta=x^prev
            live=delta!=0
            bits=(live.view(-1,8).int()*flags).sum(1).byte()
            b=asbytes(bits)+asbytes(delta[live])
        index.append([len(payload),len(b)])
        payload.extend(b)
        prev=x
        sizes.append(len(b))
        actual+=x.numel()*4
    coded=clock()
    store('natural.xor',payload);store('natural.index',canon(index))
    wrote=clock()
    tab=json.loads(Path('natural.index').read_bytes())
    with open('natural.xor','rb') as fp:
        for j in t.randperm(len(tab),generator=t.Generator(device='cuda').manual_seed(1922),device='cuda').tolist():
            a=clock()
            for i in range(j-j%4,j+1):
                q=tensor(get(fp.fileno(),tab[i][1],tab[i][0]))
                if i%4==0:rec=q.view(t.int32).clone()
                else:
                    nb=rec.numel()//8
                    live=((q[:nb,None].int()&flags[None,:])!=0).flatten()
                    rec[live]=rec[live]^q[nb:].view(t.int32)
            assert t.equal(rec,view(data[j],fields['N']).flatten().view(t.int32))
            seek.append(clock()-a)
    z=T([-0.,0.,-1.,1.]).float().view(t.int32)
    assert t.equal((z^z.flip(0))^z.flip(0),z)
    return dict(outputs=out,fields=fields,transfer=staged,layouts=durations,load_s=load_s,
        coding=dict(raw=actual,coded=len(payload),encode_s=coded-start,publish_s=wrote-coded,
            seek=summary(T(seek)),depth=3,ratio=float(T(len(payload))/actual)),generations=[x[0] for x in handles])

def lookup(access,fields,mask,cfg):
    # No original tensors, canonical fd or trainer in this process.
    seed=cfg['seed']
    rng=t.Generator(device='cuda').manual_seed(seed)
    def pick(n):return int(t.randint(n,(1,),device='cuda',generator=rng))
    import hashlib
    from reader19 import Reader,NoData
    reports={}
    for layout in ('field','step'):
        rng.manual_seed(seed)
        t0=clock()
        f,pin=access[layout+'.index']
        b=get(f)
        assert sha(b)==pin
        idx=json.loads(b)
        archive=Reader(idx,access,fields,mask)
        reader=lambda idx,k,n:archive.field(k,n)
        legal=lambda idx,*args:archive.legal(*args)
        dates=list(range(idx['first'],idx['last']+1))
        assert len(dates)==20 and idx['fields']==fields
        chosen=mask.nonzero()[pick(int(mask.sum()))]
        l,u=chosen.tolist()
        start=clock()
        # Field integrity before slicing. Record logical requests and actual bytes.
        def column(k):
            getf=lambda n:reader(idx,k,n).reshape(-1,16,1536)
            return t.cat([getf('N'),getf('D')[:96],getf('C'),getf('key'),getf('evidence')])[:,l,u].clone()
        t1=clock()
        trajectory=t.stack([column(k) for k in dates])
        elapsed=clock()-t1
        goal=20*240*4
        charged=20*sum(fields[n]['bytes'] for n in ('N','D','C','key','evidence'))
        # Whole-packet checks through independent reconstruction in increasing v3 offset order.
        tr=[];q=pick(64);site=[];losses=[];edges=[]
        timer=clock()
        for k in dates:
            pieces=[]
            for name in sorted(fields,key=lambda n:fields[n]['offset']):
                a=reader(idx,k,name)
                pieces.append(a.view(t.uint8).flatten())
            z=t.cat(pieces)
            assert sha(asbytes(z))==idx['hashes'][str(k)]
            x=panel(z,fields)
            assert not x[:,~mask].view(t.int32).any()
            tr.append(x[:,:, :].reshape(240,-1)[:,mask.flatten()])
            site.append(x[q][mask])
            # Verify slot validity, predictor and CE at the actual shifted position.
            slots=view(z,fields['slots']).reshape(96,4)
            m=view(z,fields['M']).bool()
            pos=(slots[:,2]&4095)-1
            ok=((slots[:,2]>>12)&1).bool()
            assert t.equal(ok,m.any(1)) and t.equal((slots[:,2]>>14)&4095,m.sum(1))
            assert t.equal(slots[:,0],t.arange(96,device='cuda')+96*(k-1))
            row=int(ok.nonzero()[0,0])
            assert m[row,pos[row]] and pos[row]<2047
            assert t.isfinite(view(z,fields['F'])[row,l,u]) and t.isfinite(view(z,fields['E'])[row,l,u])
            losses.append(view(z,fields['CE'])[row,pos[row]])
            assert int(view(z,fields['T512'])[384])==31
            assert t.isfinite(view(z,fields['copy_edit'])).all() and t.isfinite(view(z,fields['natural_edit'])).all()
            edges.append(view(z,fields['natural_edit'])[0,:,1].mean())
            if k==dates[-1]:
                hdr=view(z,fields['header']);raw=asbytes(hdr);size=int.from_bytes(raw[:4],'little')
                tag=json.loads(raw[4:4+size])
                assert tag['pre']==k-1 and tag['post']==k and k%20==0
                assert x[:,l,mask[l]].isfinite().all()
        scan=clock()-timer
        tr=t.stack(tr)
        s=t.stack(site)
        assert t.equal(s,tr[:,q])
        i=int(mask.flatten()[:l*1536+u].sum())
        assert t.equal(trajectory,tr[:,:,i])
        assert t.equal(archive.query(dates[-1],'N',q,l,u),trajectory[-1,q])
        win=tr.abs().argmax(1)
        loser=(t.arange(240,device='cuda')[None,:,None]!=win[:,None])
        reversals=loser[:-1]&loser[1:]&(tr[:-1]*tr[1:]<0)
        count=int(reversals.sum())
        if count:
            j,site0,address=reversals.flatten().float().argmax().item(),0,0
            assert tr[1:].reshape(-1)[j]*tr[:-1].reshape(-1)[j]<0
        # Unforeseen test: changes in the runner-up margin while winner and sign persist.
        top=tr.abs().topk(2,dim=1)
        gap=top.values[:,0]-top.values[:,1]
        val=tr.gather(1,win[:,None]).squeeze(1)
        stable=(win[:-1]==win[1:])&(val[:-1]*val[1:]>0)
        close=stable&(gap[1:]<.5*gap[:-1])
        requests=[];nbytes=0
        for which in [0,5,6,11,12,17,18,19]+[pick(20) for _ in range(24)]:
            a=clock()
            key=('N','E','A2','copy_edit')[pick(4)]
            item=reader(idx,dates[which],key)
            nbytes+=fields[key]['bytes']
            requests.append(clock()-a)
        bad=tuple(mask.logical_not().nonzero()[0].tolist())
        for args in [(dates[0],'N',*bad),(dates[-1]+1,'N',l,u),(dates[0],'O',l,u)]:
            try:legal(idx,*args)
            except NoData:pass
            else:raise AssertionError('bad query admitted')
        # Direct, aligned read sample. Pinned fds only. No cache flush.
        direct=[]
        for name,(fd,_) in access.items():
            if not name.startswith(layout) or not name.endswith('.extent'):continue
            try:
                df=os.open('/proc/self/fd/'+str(fd),os.O_RDONLY|os.O_DIRECT)
                try:
                    assert os.path.samestat(os.fstat(df),os.fstat(fd))
                    with mmap.mmap(-1,4<<20) as buf:
                        for off in [0,(pick(os.fstat(df).st_size//4096-1024))*4096]:
                            a=clock()
                            assert os.preadv(df,[buf],off)==len(buf)
                            direct.append(clock()-a)
                            assert bytes(buf)==get(fd,len(buf),off)
                finally:os.close(df)
            except OSError as e:
                assert e.errno in (errno.EINVAL,errno.EACCES,errno.EOPNOTSUPP,errno.EPERM)
                direct=[-e.errno];break
        from tiles19 import probe
        tile=probe(access,archive,mask,dates,tr,fields,scan,charged,cfg['tile_s'])
        reports[layout]=dict(tile=tile,index_s=start-t0,first_answer_s=elapsed+start-t0,logical=goal,read=charged,
            scan_s=scan,scan_GB_s=float(T(len(dates)*N)/scan/1e9),random=summary(T(requests)),random_bytes=nbytes,
            random_MB_s=float(T(nbytes)/T(requests).sum()/1e6),direct=direct,
            lost_reversal=count,stable=int(stable.sum()),stable_gap_halved=int(close.sum()),
            index_size=len(b),site_n=s.numel(),joins=len(losses),invalid_rejected=3,
            mean_loss=float(t.stack(losses).mean()),mean_effect=float(t.stack(edges).mean()))
    assert reports['field']['lost_reversal']==reports['step']['lost_reversal']
    return dict(mode='lookup',results=reports,seed=seed)
