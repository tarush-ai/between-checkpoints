"""New, local-only pressure fixture. The only reusable extents belong to this test."""
from concurrent.futures import ThreadPoolExecutor
import mmap,os,time,hashlib,json,torch as t
from pathlib import Path
from collections import deque
from metrics18 import T
from io19 import reopen,put,canon
clock=time.perf_counter
def run(item,grant):
    def read(key):
        f,h=grant[key]
        raw=os.pread(f,os.fstat(f).st_size,0)
        assert hashlib.sha256(raw).hexdigest()==h
        return raw
    def payload(key):
        a=bytearray(read(key))
        return t.frombuffer(a,dtype=t.uint8).cuda()
    receipt=json.loads(read('copy-r1/01-native.result.json'))
    state=json.loads(read('save-r1/00-native.result.json'))['full']
    freq=float(T(receipt['wall_s'])/6)
    assert .2<freq<3
    gpu={'image':payload('image')}
    for i in range(6):gpu['data%d'%i]=payload('data%d'%i)
    # Distinct enrolled extents. The same byte image occupies each extent in every pass.
    extents={}
    rows=[]
    for i in range(6):
        keys=['data%d'%i]+(['image'] if i in (2,3) else [])
        paths=[]
        for key in keys:
            tag='extent-%d-%s'%(i,key)
            paths.append((tag,key))
            extents[tag]=dict(pin=grant[key][1],size=gpu[key].numel())
            with open(tag,'xb') as f:os.posix_fallocate(f.fileno(),0,gpu[key].numel())
        rows.append(paths)
    assert gpu['image'].numel()==state['bytes'] and state['snapshot']==grant['image'][1]
    assert all(gpu['data%d'%i].numel()==51394784 for i in range(6))
    def allocate():
        return [t.empty(n,dtype=t.uint8,pin_memory=True,device='cpu') for n in (51394784,state['bytes'])]
    pool=[allocate(),allocate()]
    def copy(slot,i):
        for host,(tag,key) in zip(pool[slot],rows[i]):host.copy_(gpu[key],non_blocking=True)
        t.cuda.synchronize()
    copy(0,2);copy(1,3)
    def pass_once(name,slots,delay):
        if evidence:
            for tag,m in extents.items():reopen(tag,m['pin'])
        root=Path(name);root.mkdir()
        def write(i,slot):
            # Private scratch only. Reopen every transfer before retiring a buffer.
            for host,(tag,key) in zip(pool[slot],rows[i]):
                span=memoryview(host.numpy())
                assert hashlib.sha256(span).hexdigest()==extents[tag]['pin']
                with open(tag,'r+b',buffering=0) as f:
                    assert os.pwrite(f.fileno(),span,0)==len(span)
                    os.fsync(f.fileno())
            record=canon(dict(index=i,slot=slot,generation=i//slots+1,hashes={tag:extents[tag] for tag,_ in rows[i]}))
            put(root/(str(i)+'.published'),record)
            return clock()-start,record
        def audit(i,role,writer):
            moment,record=writer.result()
            if role==delay and i==2:time.sleep(4.)
            for tag,key in rows[i]:reopen(tag,extents[tag]['pin'])
            assert (root/(str(i)+'.published')).read_bytes()==record
            put(root/(str(i)+'.'+role),record)
            return clock()-start
        events=[];live=deque();stops=[];held=0
        def retire():
            i,p,x,y=live.popleft()
            assert i==len(events)
            a,_=p.result()
            b=x.result();c=y.result()
            assert a<=min(b,c)
            events.append([i,arrivals[i],a,b,c,clock()-start])
        arrivals=[]
        with ThreadPoolExecutor(1) as W,ThreadPoolExecutor(1) as V,ThreadPoolExecutor(1) as L:
            start=clock()
            for i in range(len(rows)):
                deadline=start+i*freq
                time.sleep(max(0.,deadline-clock()))
                while live and all(h.done() for h in list(live[0])[1:]):retire()
                if len(live)==slots:
                    t0=clock()
                    lagging=live[0][0]
                    assert lagging==len(events)
                    retire()
                    stops.append([i,lagging,t0-start,clock()-t0])
                slot=i%slots
                assert all(v[0]%slots!=slot for v in live)
                arrivals.append(clock()-start)
                copy(slot,i)
                p=W.submit(write,i,slot)
                v=V.submit(audit,i,'verify',p)
                z=L.submit(audit,i,'local',p)
                live.append((i,p,v,z))
                held=max(held,len(live))
            finish=clock()-start
            while live:retire()
            end=clock()-start
        stats=T(events)
        assert stats.shape==(6,6) and held<=slots
        assert (stats[1:,2:5]>=stats[:-1,2:5]).all()
        eligible=not stops and bool(T(end)<=freq*6)
        return dict(name=name,slots=slots,delay=delay,events=events,stops=stops,high=held,elapsed=end,
            drain=end-finish,sustained=eligible,frontier=len(events),backlog=len(live),
            passed_gap=bool(slots>1 and delay and stats[3,2]<stats[2,3:5].max()))
    evidence=[]
    for name,count,delay in [('one',1,''),('two',2,''),('two-slow',2,'verify'),('one-slow',1,'verify'),('local-slow',2,'local')]:
        evidence.append(pass_once(name,count,delay))
    for tag,m in extents.items():reopen(tag,m['pin'])
    # Independent gate from local immutable publication and both ACK sequences.
    for q in evidence:
        for i in range(6):
            stem=Path(q['name'])/str(i)
            s=stem.with_suffix('.published').read_bytes()
            assert s==stem.with_suffix('.verify').read_bytes()==stem.with_suffix('.local').read_bytes()
            assert json.loads(s)==dict(index=i,slot=i%q['slots'],generation=i//q['slots']+1,hashes={tag:extents[tag] for tag,key in rows[i]})
        checks=T(q['events'])
        ok=(checks[-1,5]<=6*freq) and (checks[q['slots']:,0]*freq+0.01>=checks[:-q['slots'],3:5].amax(1)).all()
        assert q['sustained']==bool(ok)
    pairs=[all(q['sustained'] for q in evidence[:4] if q['slots']==i) for i in (1,2)]
    return dict(period=freq,extents=extents,passes=evidence,D144='YES' if any(pairs) else 'NO',D145='OPEN',
        field_order=['index','submission','fsync','verifier','second_local_reader','retired'],images='same sealed DC23 checkpoint twice')
