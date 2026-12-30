"""Independently edit the full sequence and use unnormalized target logits, explicit attention."""
from lab32 import *
def check(nets,roster,menu,values,original):
    outcomes=[];mask=[]
    for i,w in enumerate(nets):
        tasks=[]
        for a in range(2):
            splits=[]
            for b in (1,2):
                x,y=menu(a,b)
                def evaluate(edit):
                    z,_=passnet(w,x,edit=edit,grad=False,explicit=True)
                    r=(z[:,-1]@w['ff_out.weight'].T).double()
                    p=r.gather(1,y)
                    return r.logsumexp(1)-p[:,0],p[:,0]-p[:,1]
                pristine,gap=evaluate(None)
                layer_rows=[]
                for l in range(16):
                    ids=roster[a,l]
                    cells=[]
                    for u in ids:
                        def replace(j,kind,v):
                            if j==l and kind=='prod':
                                v=v.clone()
                                v[:,-1,u]=0.
                            return v
                        changed,_=evaluate(replace)
                        cells.append((changed-pristine).view(128,2).mean(0))
                    layer_rows.append(t.stack(cells))
                    if l%4==0:tick()
                splits.append(t.stack(layer_rows))
                mask.append((gap.view(-1,2)>0).sum(0)>=96)
            tasks.append(t.stack(splits))
        outcomes.append(t.stack(tasks))
        print('REBUILT',i,tick(),flush=True)
    by_dir=t.stack(outcomes)
    eligible=t.stack(mask).view(2,2,2,2).all(3).all(2)
    point=by_dir.sum(-1)/2
    diff=point-point[...,-1:]
    hard=(point>.001)&(diff>.001)&(by_dir>0).all(-1)
    decision=hard.all(2)&eligible[:,:,None,None]
    voters=decision[0,:,:,0]&eligible[1,:,None]
    matches=(decision[1]&voters[:,:,None]).sum(1)
    return dict(max_abs=(point-values[...,0]).abs().max(),max_net=(diff-values[...,4]).abs().max(),
        decisions=decision.numel(),flips=(decision!=original).sum(),identical=t.equal(decision,original),
        reference=voters.sum(1),locations=matches,clean=eligible)
