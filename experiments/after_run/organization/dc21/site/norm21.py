"""X21.A. No access to older releases or individual examples."""
import os,json,torch as t,hashlib
def run(item,grant):
    D='cuda:0'
    def read(n):
        f,h=grant[n]
        raw=os.pread(f,os.fstat(f).st_size,0)
        assert hashlib.sha256(raw).hexdigest()==h
        return raw
    def get(slot,j):
        data=read('weights%d_%d'%(slot,j))
        a=t.frombuffer(bytearray(data),dtype=t.float32).cuda()
        assert len(a)==76394880 and a.isfinite().all()
        return a
    allrows=[]; summaries=[]
    for age in (0,4,8):
        rs=[json.loads(read('row'+str(a))) for a in range(age,age+4)]
        u1,u2=[age+n for n,v in enumerate(rs) if v['item']['line']=='U']
        d1,d2=[age+n for n,v in enumerate(rs) if v['item']['line']=='D']
        start=rs[0]['item']['parent']
        assert all(r['parent']==rs[0]['parent'] and r['bank']==rs[0]['bank'] for r in rs)
        denom=(get(d1,2).double()-get(d1,0)).norm()
        assert denom>0
        loss=t.tensor([[r[7] for r in a['rows']] for a in rs],device=D,dtype=t.float64)
        assert t.equal(loss[d1-age],loss[d2-age])
        for a,b in [(u1,u2),(u1,d1),(u2,d1)]:
            x,y=loss[a-age],loss[b-age]
            m=x==y
            similar=(x*1e4).round()==(y*1e4).round()
            diff=(~m).nonzero().flatten()
            summaries.append(dict(k=start,a=a,b=b,first=None if not len(diff) else int(diff.min())+1,exact=int(m.sum()),
                four=int(similar.sum()),saved_exact=int(m[19::20].sum()),saved_four=int(similar[19::20].sum()),
                max_ce=float((x-y).abs().amax())))
        for j in range(3):
            x=get(u1,j);y=get(u2,j);z=get(d1,j)
            assert t.equal(z.view(t.int32),get(d2,j).view(t.int32))
            delta=lambda a,b:a.double()-b.double()
            e1=delta(x,z);e2=delta(y,z)
            s=t.stack([delta(x,y).norm(),e1.norm(),e2.norm()])
            words=lambda a,b:(a.view(t.int32)!=b.view(t.int32)).sum()
            count=t.stack([words(x,y),words(x,z),words(y,z)])
            # Independent split/chunk evaluation using norm from dot products.
            squares=t.zeros(3,device=D,dtype=t.float64)
            matches=t.zeros(3,device=D,dtype=t.int64)
            for a,b,c in zip(x.split(2**22),y.split(2**22),z.split(2**22)):
                for i,(p,q) in enumerate([(a,b),(a,c),(b,c)]):
                    v=(q.double()-p.double())
                    squares[i]+=v.dot(v)
                    matches[i]+=p.view(t.uint8).reshape(-1,4).ne(q.view(t.uint8).reshape(-1,4)).any(1).sum()
            assert t.equal(count,matches)
            assert t.allclose(s,squares.sqrt(),atol=1e-13,rtol=1e-9)
            cos=e1.dot(e2)/(s[1]*s[2]) if s[1]*s[2]>0 else None
            allrows.append(dict(k=start,horizon=20*(j+1),count=count.tolist(),fraction=(count.double()/len(x)).tolist(),
                l2=s.tolist(),relative=(s/denom).tolist(),strict_motion=float(denom),cos=float(cos) if cos is not None else None))
    def table(field):
        x=t.tensor([v[field] for v in allrows],device=D,dtype=t.float64)
        return dict(twins=[float(x[:,0].min()),float(x[:,0].max())],vs_strict=[float(x[:,1:].min()),float(x[:,1:].max())])
    l=t.tensor([[v[q] for q in ['exact','four','saved_exact','saved_four']] for v in summaries],device=D)
    return dict(rows=allrows,loss=summaries,fraction=table('fraction'),relative=table('relative'),collisions=l.sum(0).tolist())
