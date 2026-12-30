"""Re-read only the selected connected windows. Follow the former winning coordinate after another site overtakes it."""
from observe17 import panel
from common11 import *
from concurrent.futures import ThreadPoolExecutor
def run(s):
    v=h.doc("reportmirror")
    data=prior('mirror')
    roster=data['roster']
    selected=T(v['draw'],I)
    legal=visible().flatten().nonzero().flatten()
    result={};cases=[];dates=[];check=[];example=[]
    with ThreadPoolExecutor(4) as ex:
        for k in v['inspect']:
            rows=roster[roster[:,0]==k]
            assert len(rows) and (rows[:,1]==k+20).all()
            ctl=rows[:,4]>=0
            j=t.cat([rows[:,2],rows[ctl,4]])
            target=t.cat([rows[:,3],rows[ctl,3]])
            at0=ar(len(j))
            vals=[];best=[];win=[];ranks=[]
            jobs={q:ex.submit(h.raw,'obs'+str(k+q)) for q in range(4)}
            for q in range(21):
                p=jobs.pop(q).result()
                if q+4<21:jobs[q+4]=ex.submit(h.raw,'obs'+str(k+q+4))
                z=panel(obs(k+q,bytearray(p)),legal[j])
                peak=z.abs().argmax(0)
                values=z[target,at0]
                vals.append(values);win.append(peak==target);best.append(peak)
                ranks.append((z.abs()>values.abs()).sum(0)+1)
                del p
            t0=t.stack(vals,1)
            w=t.stack(win,1)
            spots=t.stack(best,1)
            r=t.stack(ranks,1)
            assert w[:,[0,-1]].all()
            assert t.equal(t0[:len(rows),[0,-1]],data['endpoints'][roster[:,0]==k])
            note=t0[:,0]*t0[:,-1]
            assert (note[:len(rows)]<0).all() and (note[len(rows):]>0).all()
            changes=t0[:,1:]*t0[:,:-1]<0
            sides=w[:,1:].long()+w[:,:-1].long()
            count=changes.sum(1)
            zero=(t0==0).any(1)
            assert ((count[:len(rows)]%2==1)|zero[:len(rows)]).all()
            pair=t.stack([count==0,count==1,count>=2,zero,w.all(1),*((changes&(sides==b)).any(1) for b in (0,1,2)),r.max(1).values,(~w[:,1:-1]).all(1)],1).long()
            raw=pair[:len(rows)]
            cell=t.stack([raw.sum(0),raw[ctl].sum(0),pair[len(rows):].sum(0)])
            size=t.stack([T(len(rows),I),ctl.sum(),ctl.sum()])
            result[k]=dict(n=size,counts=cell,worst_rank=r[:len(rows)].max(),ties=zero.sum())
            if k==40:
                pick=(legal[j]==14*1536+639).nonzero().flatten()
                assert len(pick)
                u=pick[0]
                example=[t0[u],spots[u],r[u]]
                emit("CASE",[k,j[u],target[u],*example])
            if (selected==k).any():
                cases.append(cell);dates.append(k);check.append(size)
            tick()
    out=t.stack(cases);mass=t.stack(check)
    day=T(dates,I)
    totals=t.stack([t.cat([mass[mask].sum(0)[:,None],out[mask].sum(0)],1)
        for mask in [day>=0,day<9684,(day>=9684)&(day<19368),day>=19368]])
    return dict(totals=totals,dates=day,per=result,one=totals[0,0,2].double()/totals[0,0,0],
            window_average=(out[:,0,1]/mass[:,0]).double().mean()),dict(summary=out)
