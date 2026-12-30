"""Short-window information costs on masked observations. No scientific candidate search."""
import torch as t
from metrics18 import T,summary
from format19 import view,panel
def policy(access,fields,mask,cfg,docs):
    from jobs19 import load,clock
    D='cuda';gen=t.Generator(device=D).manual_seed(cfg['seed'])
    results={};start=clock()
    for tag,files in access.items():
        A=[];effects=[];sample=[];ties=[]
        for row in files:
            z=load(row)
            a=panel(z,fields)[:,mask]
            assert t.isfinite(a).all()
            A.append(a)
            effects.append(view(z,fields['natural_edit'])[0,:,1].clone())
            # F and E are aligned by row but their supports differ (one sample vs the row).
            v=view(z,fields['M']).bool()
            present=v.any(1)
            f=view(z,fields['F'])[present][:,mask]
            e=view(z,fields['E'])[present][:,mask]
            sample.append(t.stack([v.sum(),present.sum(),(f==0).sum(),(e==0).sum()]))
            # Sign-bit and location decode, including the mask boundary.
            arg=view(z,fields['arg'])[:,mask]
            assert ((arg&131071)<98304).all()
            ties.append((a.abs().topk(2,dim=0).values.diff(dim=0)==0).sum())
        x=t.stack(A);e=t.stack(effects)
        n=len(files)
        t0=clock()
        best=x.abs().argmax(1)
        amp=x.gather(1,best[:,None]).squeeze(1)
        standing=x[:,:64].abs().argmax(1)
        audits=t.randperm(n,device=D,generator=gen)[:max(1,n//10)]
        off=best>=64
        rotate=[]
        for i,q in enumerate(x):
            choices=t.cat([t.arange(32,device=D),32+((t.arange(32,device=D)+32*i)%208)])
            rotate.append(choices[q[choices].abs().argmax(0)])
        rot=t.stack(rotate)
        policies={}
        # Equal additions per window at k=2. Compare properties on a held monitor,
        # unselected effects and losing sites. Trigger uses no knowledge of the future.
        moves=(amp.diff(dim=0).abs().mean(1))
        num=2
        schedule=[0]
        threshold=T(.01)
        for j in range(1,n-1):
            # Only the signed winners are available continuously in the trigger lane.
            if len(schedule)<num+1 and (j>=n-1-(num+1-len(schedule)) or (j>1 and moves[j-2]>threshold)):
                schedule.append(j)
        for name,ids in [('endpoints',[0,n-1]),('midpoints',[0,n//3,2*n//3,n-1]),
             ('uniform',[0,*sorted((t.randperm(n-2,device=D,generator=gen)[:2]+1).tolist()),n-1]),
             ('trigger',schedule+[n-1])]:
            idx=t.tensor(ids,device=D)
            p={}
            for k,y in [('level',amp.abs()),('movement',(amp-amp[:1]).abs()),('deletion',(e-e[:1]).abs()),
                    ('loser',x[:,120])]:
                peak=y.amax(0)
                # Within-opportunity retrospective 80% peak crossing, diagnostic only.
                yes=peak>0
                hit=y>=.8*peak
                miss=yes&~hit[idx].any(0)
                first=hit.int().argmax(0)
                quiet=(y[0]-y[-1]).abs()<=peak.abs()*.1
                first_seen=idx[hit[idx].int().argmax(0)]
                p[k]=[int(yes.sum()),int(miss.sum()),int((miss&quiet).sum()),int(((first_seen!=first)&yes&~miss).sum())]
            policies[name]=dict(steps=idx.tolist(),risks=p)
        # Separately measure loss when downcasting the physical standing bank.
        near=[]
        for v in (x.half().float(),x.bfloat16().float()):
            b=v.abs().argmax(1)
            sign=v.gather(1,b[:,None]).squeeze(1).sign()
            near.append([int((b!=best).sum()),int((sign!=amp.sign()).sum()),int((v.sign()!=x.sign()).sum()),
                int((v.abs().topk(2,dim=1).values.diff(dim=1)==0).sum())])
        # Distinguish a continuity question from an inexpensive peak-level question.
        lost=(x[1:]*x[:-1]<0)&(t.arange(240,device=D)[None,:,None]!=best[:-1,None])&(t.arange(240,device=D)[None,:,None]!=best[1:,None])
        covered=t.zeros(n,240,device=D,dtype=t.bool);covered[:,:64]=True;covered[audits]=True
        cover=covered[1:]&covered[:-1]
        observed=lost&cover[:,:,None]
        results[tag]=dict(n=n,sites=x.size(2),audit_dates=audits.tolist(),miss64=int((standing!=best).sum()),
            missed_rotation=int((rot!=best).sum()),false_turn=int(((rot[1:]!=rot[:-1])&(best[1:]==best[:-1])).sum()),
            ties=int(t.stack(ties).sum()),switch=int((best[1:]!=best[:-1]).sum()),opportunities=best.numel(),
            signed_loser=int(lost.sum()),available=int(observed.sum()),missing=int((lost&~observed).sum()),
            fp16_bf16=near,training=t.stack(sample).sum(0).tolist(),policies=policies,policy_s=clock()-t0)
        del A,x,v
    # 64-bit prospective location format. Exact first-tie, sign and validity are independent.
    i=t.tensor([0,98303,131071,131072,196607,2**32-1],device=D)
    tests=[]
    for half in [0,1]:
        for sign in [0,1]:
            for ok in [0,1]:
                q=i+(sign<<32)+(ok<<33)+(half<<34)
                tests.append(t.equal(q%(2**32),i) and ((q//2**32)%2==sign).all() and
                    ((q//2**33)%2==ok).all() and (q//2**34==half).all())
    assert all(tests) and T([-1.,1.,0.]).abs().argmax()==0
    return dict(results=results,packed_cases=48,seconds=clock()-start)
