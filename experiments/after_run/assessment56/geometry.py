from lib import *
X=arr('panel').long()
ref={}
def reader(w,i,h,n):
    h=h.flatten(0,1);n=n.flatten(0,1)
    u,g=(W(w,i,'ff_proj')*W(w,i,'ff_norm')).chunk(2,0)
    v=W(w,i,'ff_out').T
    keep=mask[i].nonzero().flatten()
    r=t.rsqrt(h.square().mean(1,True)+1e-6)
    z=h*r;up=z@u.T;gate=z@g.T
    f=F.silu(gate);fp=gate.sigmoid()*(1+gate*(1-gate.sigmoid()))
    order=v[keep].norm(dim=1).argsort()
    ns=keep[order.roll(1)[order.argsort()]]
    def slope(vv,j):
        dz=(z@vv.T)/384
        return r*(f[:,j]*((u[j]*vv).sum(1)-up[:,j]*dz)+up[:,j]*fp[:,j]*((g[j]*vv).sum(1)-gate[:,j]*dz))
    a=slope(v[keep],keep)
    mu=a[:512].mean(0)
    rank=mu.abs().topk(16).indices
    if i not in ref:ref[i]=(rank,mu[rank].sign())
    idx=t.cat([ref[i][0],rank]);sg=t.cat([ref[i][1],mu[rank].sign()]).reshape(2,16)
    I0=keep[idx];vv=v[I0];null=unit(v[ns[idx]])*vv.norm(dim=-1,keepdim=True)
    ac=a[512:,idx];bc=slope(null,I0)[512:]
    p=n[512:,I0]
    e=p.square()
    hc=h[512:]@vv.T/384
    def fd(tau):
        delta=tau*p
        scale=(r[512:].reciprocal().square()+2*delta*hc+delta.square()*vv.square().mean(1)).rsqrt()
        def proj(q):return (h[512:]@q[I0].T+delta*(vv*q[I0]).sum(1))*scale
        return (proj(u)*F.silu(proj(g))).square()
    finite=(fd(.01)-fd(-.01))/.04
    cap=ac.abs().quantile(.99,dim=0)
    clip=ac.clamp(-cap,cap)
    def docs(x):return x.view(-1,64,2,16).double().mean(1)
    rows=[]
    norm=vv.norm(dim=-1).view(2,16)
    unity=ci(((docs(ac-bc)/norm)*sg).mean(2),5.25)
    for value,ctrl,weight,trim,fd0 in [(ac,bc,t.ones_like(e),clip,ac),(ac*e,bc*e,e,clip*e.minimum(e.quantile(.99,dim=0)),finite)]:
        den=docs(weight)
        dif=docs(value-ctrl)
        val=dif.mean(0)/den.mean(0).clamp_min(1e-20)
        bounds=ci((sg*((dif-val*den)/den.mean(0).clamp_min(1e-20)+val)).mean(2),5.25)
        counts=t.stack([(docs(y).mean(0).sign()==sg).sum(1) for y in (value,ctrl,trim,fd0)],1)
        ok=(counts[:,[0,2,3]]==16).all(1)&(bounds[:,1]>0)&(unity[:,1]>0)
        rows.append(t.cat([ok[:,None],counts,bounds,unity],1))
    return t.cat(rows),keep[rank],(keep[rank][:,None]==keep[ref[i][0]]).sum()
def matrices(w):
    return [t.stack([W(w,i,name) for i in range(16)]) for name in ('attn_out','ff_out')]
def spec(w):
    S=[];diff=[]
    for i,a in enumerate(matrices(w)):
        s=t.linalg.eigvalsh(a.double()@a.double().mT).clamp_min(0).sqrt()
        S.append(s/s.sum(1,True))
        diff.append((unit(a.flatten(1))-final[i]).norm(dim=1))
    return t.cat(S),t.cat(diff)
def output(w):
    return vocabulary(w,forward(w,X[72:120,:32]))
if __name__=="__main__":
    date=M['model_dates']
    assert date[-1]==29052 or Path('in_anchors').exists()
    last=getw(29052)
    final=[unit(a.flatten(1)) for a in matrices(last)]
    end=output(last)
    def one(w):
        x=w['wte.weight'][X[:72]]
        rows=[];idx=[];over=[]
        for i in range(16):
            x,n,h,*_=oracle.block(w,i,x,record=True)
            r,u,q=reader(w,i,h,n);rows.append(r);idx.append(u);over.append(q)
        return dict(slopes=t.stack(rows),units=t.stack(idx),overlap=t.stack(over))
    start=clock()
    out={};spectra=[]
    for k in reversed(date):
        w=last if k==29052 else getw(k)
        r=one(w)
        s,d=spec(w);spectra.append(s)
        r.update(movement=d,js=ci(js(output(w).double(),end.double()),5.25))
        out[k]=packout(r)
        del w
        log('geometry',k,round(clock()-start,2))
    sp=t.stack(spectra[::-1]).transpose(0,1).contiguous()
    dist=t.cdist(sp,sp,p=1)/2
    diam=dist.flip((1,2)).cummax(1).values.cummax(2).values.flip((1,2)).diagonal(dim1=1,dim2=2)
    for j,k in enumerate(date):out[k].update(diam=packout(diam[:,j]))
    save(**{'geometry.json':dict(states=out,wall=clock()-start,peak=t.cuda.max_memory_allocated())})
