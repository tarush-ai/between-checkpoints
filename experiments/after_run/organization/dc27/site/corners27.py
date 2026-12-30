"""Same query, full physical suffix. No forwarding of edited evidence into sampling."""
from uses27 import *
from project27 import lab
import copy
def nominate(a,v,tr,f,k):
    # Each prompt and layer is its own propensity stratum. Preserve sampling zeros.
    raw,unit=tr
    def move(a,v):
        return (a[-1]-a[0]).abs()*v[0].norm(dim=-1)-a[0].abs()*(v[-1]-v[0]).norm(dim=-1)
    dis=move(a,v).sign().to(t.int8)
    scale=v.norm(dim=-1)
    alt=move(a*scale[:,None],v/scale[:,:,None]).sign().to(t.int8)
    cols=t.stack([raw,dis,f[0]['end'],f[0]['mean'],f[0]['guard'],unit,alt,f[1]['mean']])
    select=(raw*dis<0)
    agree=raw*dis>0
    def draw(q,n,seed):
        j=q.flatten().nonzero().flatten()
        return j[at(len(j),k+seed)[:n]]
    j=draw(select,384,2707)
    # uniform with replacement among agreements in the same exact prompt and layer
    cand=agree.reshape(-1,96)[j//96]
    ok=cand.any(-1)
    h0=t.rand(cand.shape,generator=gen(k+2708),device=D).masked_fill(~cand,-2).argmax(1)
    m=(j//96*96+h0)[ok]
    r=at(raw.numel(),k+2709)[:192]
    q=draw(unit*alt<0,128,2710)
    # An additional explicitly enriched high-displacement screen, separate denominator.
    big=(a[-1]-a[0]).abs()*v[0].norm(dim=-1)+a[0].abs()*(v[-1]-v[0]).norm(dim=-1)
    hi=big.flatten().masked_fill(~select.flatten(),-1).topk(min(128,int(select.sum()))).indices
    samples=[j,m,r,q,hi]
    key=t.cat(samples)
    sid=t.cat([i+t.zeros_like(x) for i,x in enumerate(samples)])
    return key,sid,cols.flatten(1)[:,key],dict(seal=pin(t.stack((key,sid))),eligible=t.stack([
        select.sum(),agree.sum(),(raw==0).sum(),(dis==0).sum(),(unit*alt<0).sum(),
        (raw*f[0]['end']<0).sum(),(raw*f[0]['mean']<0).sum(),(~ok).sum()]),
        draws=list(map(len,samples)),forecast=pin(cols),by_prompt=select.sum(1))
def suffix(c,l,idx,y,hyp):
    sub=copy.copy(c)
    sub.g=[(k[idx],v[idx]) if b>l else None for b,(k,v) in enumerate(c.g)]
    state=sub.suffix(l,hyp.float())
    logits=nn.linear(state,c.w['ff_out.weight']).double().log_softmax(-1)
    ii=y[idx].expand(state.size(0),-1,-1)
    pair=logits.gather(-1,ii)
    tv=.5*(logits.exp()-logits[-1:].exp()).abs().sum(-1)
    return t.cat([pair,tv[:,:,None]],2)
def geometry(a,v,cols,i,j):
    z=a[:,cols//1536,cols%1536]
    d=v[:,cols%1536]
    return z[i],z[j],d[i],d[j],z,d
def arms(C,a,v,u,y,L,keys,i,j,recipient,radial,verify=False):
    order=(keys%1536//96).argsort()
    idx=keys[order]
    llist=(idx%1536//96).bincount(minlength=16).tolist()
    x,z,v0,v1,hist,dirs=geometry(a,v,idx,i,j)
    w=t.stack((v0,v1))
    b=t.stack((x,z))
    if radial:
        ns=w.norm(dim=-1);b=b*ns;w=w/ns[...,None]
    shift=(b[:,None,:,None]*w[None]).flatten(0,1)
    rec=3*recipient
    c=C[[i,j][recipient]]
    delta=shift-shift[rec:rec+1]
    da=delta[rec^2];dv=delta[rec^1]
    dA=da.norm(dim=-1);dV=dv.norm(dim=-1)
    dose=t.minimum(dA,dV)
    def match(x):return x*(dose/x.norm(dim=-1).clamp_min(1e-30))[:,None]
    # Wrong direction is an orthogonal-coordinate permutation at the same delivered norm.
    patches=t.cat((delta,match(da)[None],match(dv)[None],match(da.roll(1,-1))[None],delta[rec:rec+1]))
    equal=(patches[4:7].norm(dim=-1)-dose).abs().max()
    assert equal<1e-8
    envelope=(hist.abs()*dirs.norm(dim=-1)).amax(0)
    support=(shift.norm(dim=-1).amax(0)<=2*envelope)&(dose>0)
    tab=[];at0=0;ref=[];delivery=[]
    for l,n in enumerate(llist):
        for start in range(at0,at0+n,48):
            h0=slice(start,min(start+48,at0+n))
            r=idx[h0]//1536
            f=c.before[l+1] if l<15 else c.end
            base=f[r].double()
            data=base[None]+patches[:,h0]
            delivered=(data.float().double()[4:7]-base).norm(dim=-1)
            delivery.append((delivered-dose[h0]).abs().amax(0))
            out=suffix(c,l,r,y,data)
            if verify and not ref:
                # Independent all-prefix computation without any suffix cache.
                def edit(layer,kind,value):
                    if l!=layer or kind!='write':return value
                    value=value.clone()
                    value[:,-1]+=patches[:4,start].float()
                    return value
                zz=passnet(c.w,c.ids[r[:1]].expand(4,-1),edit,False,True)[0]
                comp=rawscore(c.w,zz[:,-1],y[r[0]])
                ref.append((out[:4,0,0]-comp[:,0]).abs().amax())
            tab.append(out)
        at0+=n
    out=t.cat(tab,1)
    lp=out[:,:,0];y0,y1,y2,y3=lp[:4]
    sham=(lp[-1]-L[[i,j][recipient],idx//1536,0]).abs()
    assert (lp[rec]-lp[-1]).abs().max()<.0001
    A=((y2-y0)+(y3-y1))/2;V=((y1-y0)+(y3-y2))/2
    assert ((A-V)-(y2-y1)).abs().max()<1e-11 and ((A+V)-(y3-y0)).abs().max()<1.e-11
    ds=t.cat(delivery)
    inv=order.argsort()
    val=t.stack([A,V,y3-y2-y1+y0,y2-y0,y3-y1,y1-y0,y3-y2,
                 (lp[4]-lp[-1]).abs()-(lp[5]-lp[-1]).abs(),(lp[6]-lp[-1]).abs(),
                 out[:4,:,2].amax(0),((lp[:4]-out[:4,:,1])-(lp[-1]-out[-1,:,1])).abs().amax(0),
                 sham,dA,dV,dose,ds,support.double(),lp[2]-lp[1],
                 (lp[2].exp()-lp[1].exp()),(lp[:4].exp()-lp[-1].exp()).abs().amax(0)])
    return val[:,inv],t.stack(ref) if ref else None
def trial(C,a,v,u,y,L,cal,key,sid,pred):
    details={};raw={};checks=[];start=tick()
    for i,j,which,conv in [(0,1,0,0),(9,10,0,0),(9,10,1,0),(10,11,0,0),(10,11,1,0),
                            (0,20,0,0),(0,20,1,0),(0,20,0,1),(0,20,1,1)]:
        tag=f'{i}_{j}_{which}_{conv}'
        x,check=arms(C,a,v,u,y,L,key,i,j,which,conv,j==20)
        if check is not None:checks.append(check)
        raw[tag]=x
        if j==1:prior=x[0].abs()-x[1].abs()
        delta=x[0].abs()-x[1].abs()
        resolved=lab(delta,.001)
        d=lab(x[7],.001)
        clean=(cal[[i,j]]>=24).all()
        valid=(x[16]>0)&(x[11]<.0005)&clean
        match=valid&(x[15]<t.minimum(x[14]*.01,t.full_like(x[14],.0005)))
        P=t.cat((pred,lab(prior,.001)[None]))
        q=(P==resolved)&(resolved!=0)
        signed=lab(x[17],.001)
        win=pred[5] if conv else pred[0]
        movement=pred[6] if conv else pred[1]
        strata=[]
        for s in range(5):
            hit=sid==s
            ok=valid&hit&(resolved!=0)
            equal=match&hit&(d!=0)
            comp=ok&(win*movement<0)
            sl=hit&valid
            strata.append(dict(n=t.stack([p.sum() for p in (hit,sl,hit&(resolved!=0),ok,equal,
                   comp,comp&(win==resolved),comp&(movement==resolved),comp&(P[-1]==resolved),
                   comp&(P[-1]!=0),ok&(signed==win),ok&(signed!=0),ok&(signed!=resolved),
                   ok&(resolved>0),ok&(resolved<0),equal&(d==win),equal&(d==movement),
                   ok&(x[8]<=.0005),ok&(x[19]>=.001))]),
                   correct=(q&ok).sum(1),abs=x.abs()[:,hit].sum(1),signed=x[:,hit].sum(1)))
        details[tag]=dict(clean=clean,strata=strata,parity=x[11].amax(),delivered=x[15].amax(),
                         mx=delta.abs().amax(),identity=(x[17]-x[0]+x[1]).abs().max())
    r=raw['0_20_0_0'];p=raw['0_20_1_0']
    def classify(z):return lab(z[0].abs()-z[1].abs(),.001)
    true=classify(r);rev=classify(p)
    ids=(sid==0)&(r[16]>0)&(r[11]<.0005)&(true!=0)&(cal[[0,20]]>=24).all()
    direct=(r[3]+r[4]).abs()-(r[5]+r[6]).abs()
    assert t.equal(true,lab(direct,.002))
    # Per-family cluster counts and paired wins retained without tokens.
    masks=t.stack((ids,ids&(pred[0]==true),ids&(pred[1]==true),ids&(lab(prior,.001)==true),
                   ids&(rev!=0),ids&(rev==true),ids&(true==lab(r[7],.001)),ids&(pred[2]==true),
                   ids&(pred[3]==true),ids&(pred[4]==true)))
    clusters=(masks[:,None]&(key//3072==ar(32)[:,None])).sum(-1)
    return dict(cells=details,clusters=clusters,full=t.cat(checks),time=tick()-start)
