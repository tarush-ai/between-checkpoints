"""P4 delivery rehearsal on sealed discovery packets. No claim of in-training cost."""
from io19 import put,reopen,canon,N
from format19 import tensor,asbytes,panel,sha,view
import torch as t
from metrics18 import T,summary
from pathlib import Path
D='cuda'
def build(access,fields,mask,cfg):
    from jobs19 import load,clock
    out={};ret={};panels={}
    start=clock()
    for tag,rows in access.items():
        data=t.stack([load(r) for r in rows])
        x=t.stack([panel(buf,fields) for buf in data])[:,:,mask]
        n=len(rows);assert n==20
        begin=clock()
        best=x.abs().argmax(1);amp=x.gather(1,best[:,None]).squeeze(1)
        schedule=cfg['audits'][tag]
        assert len(set(schedule))==2 and all(0<=j<n for j in schedule)
        off=(t.arange(240,device=D)[None,:,None]!=best[:,None])
        lost=off[:-1]&off[1:]&(x[:-1]*x[1:]<0)
        cover=t.zeros(n,240,device=D,dtype=t.bool)
        cover[:,:64]=True;cover[schedule]=True
        seen=(cover[:-1]&cover[1:])[:,:,None]
        risks={}
        for threshold in [0.,.001,.01,.1]:
            large=x.abs()>threshold*amp.abs()[:,None]
            yes=lost&large[1:]&large[:-1]
            risks[str(threshold)]=[int(yes.sum()),int((yes&~seen).sum()),int((yes&~seen).any(1).any(0).sum())]
        panels[tag]=dict(risks=risks,elapsed=clock()-begin)
        # One representative 20-step physical object set. All non-thinned
        # legacy controls stay present. Full row and fixed products at audits.
        if rows[0][0]!=4321:continue
        omitted={'D','C','key','evidence','E','F'}
        costs=[]
        for j,(r,v) in enumerate(zip(rows,data)):
            a=clock()
            z=panel(v,fields)
            idx=z.abs().argmax(0)
            value=z.gather(0,idx[None]).squeeze(0)
            idx.masked_fill_(~mask,-1)
            value.masked_fill_(~mask,0.)
            assert t.equal(idx[mask],best[j]) and t.equal(value[mask],amp[j])
            parts=[('winner_id',idx.int()),('winner',value)]
            for name in sorted(fields,key=lambda n:fields[n]['offset']):
                if name in omitted and j not in schedule:continue
                parts.append((name,view(v,fields[name])))
            packed=t.cat([u.contiguous().view(t.uint8).flatten() for _,u in parts])
            b=clock()
            name=f'partial{r[0]}.extent'
            body=asbytes(packed)
            out[name]=sha(body)
            put(name,body);reopen(name,out[name])
            c=clock()
            # Decode each recovered field from authenticated bytes.
            reopened=tensor(Path(name).read_bytes())
            pos=0;mapping={}
            for key,q in parts:
                nbytes=q.element_size()*q.numel()
                mapping[key]=[pos,nbytes]
                actual=reopened[pos:pos+nbytes]
                assert t.equal(actual,q.contiguous().view(t.uint8).flatten())
                pos+=nbytes
            assert pos==len(body)
            ret[name]=dict(parts=mapping,source=r[2],k=r[0],size=pos,digest=out[name],audit=j in schedule)
            costs.append([b-a,c-b,clock()-c,pos])
        retbytes=canon(ret)
        put('partial.index',retbytes);out['partial.index']=sha(retbytes);reopen('partial.index',out['partial.index'])
        stats=dict(raw_bytes=n*N,retained_bytes=int(T(costs)[:,3].sum()),index=len(retbytes),
            service_s=[summary(x) for x in T(costs)[:,:3].T],audits=schedule)
    return dict(outputs=out,stats=stats,panels=panels,seconds=clock()-start)
