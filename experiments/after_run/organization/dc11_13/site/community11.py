"""Construction, prospective nomination and blinded later family transfer."""
from tasks11 import *
def unit(x):return x/x.norm(dim=-1,keepdim=True).clamp_min(1e-70)
def graph(x):
    f=unit(x.reshape(len(x),-1))
    return f@f.T
def nb(z):return (z-3*t.eye(len(z),device=D)).topk(8,dim=1).indices
def overlap(x,y):
    a,b=nb(x),nb(y)
    return ((a[:,:,None]==b[:,None,:]).any(2)).double().mean(1)
def axes(y):
    # [family, bit 1, bit 2, unit] common prefixes, before either question.
    v=y.view(-1,2,2,2,y.shape[-1])
    assert (v[:,:,:,0]-v[:,:,:,1]).abs().max()<1e-5
    a=v[:,:,:,0]
    return t.stack([a[:,1].mean(1)-a[:,0].mean(1),a[:,:,1].mean(1)-a[:,:,0].mean(1),a[:,0,0]+a[:,1,1]-a[:,0,1]-a[:,1,0]],1)
def profiles(z,writer,u,loss):
    a=z.T-z.mean(0)[:,None]
    f=graph(a)
    raw=graph(writer)
    net=graph(u.transpose(0,1))
    avg=t.bmm(unit(u),unit(u).transpose(1,2)).mean(0)
    # Split query, label and use held constant. Permute family independently by neuron.
    n=len(u)//8
    order=t.rand((64,n),device=D,generator=gen(95311)).argsort(1)
    factors=u.norm(dim=-1).T.reshape(64,n,8).gather(1,order[:,:,None].expand(-1,-1,8))
    shuffled=unit(u)*factors.flatten(1).T[:,:,None]
    # Out-of-fold losses as a nuisance predictor of vector amplitude.
    nuisance=loss.double().view(n,8)
    l=nuisance-nuisance.mean(0)
    amp=u.norm(dim=-1).view(n,8,64)
    residual=t.empty_like(amp)
    for i in range(2):
        tr=ar(n)%2==i
        beta=(l[tr,:,None]*amp[tr]).sum(0)/(l[tr].square().sum(0)[:,None]+1e-15)
        residual[~tr]=amp[~tr]-beta*l[~tr,:,None]
    adjusted=graph((unit(u)*residual.flatten(0,1)[:,:,None]).transpose(0,1))
    sv=t.linalg.eigh(net)
    drop=net-sv.eigenvalues[-1]*sv.eigenvectors[:,-1,None]@sv.eigenvectors[:,None,-1].T
    ca=axes(z)
    role=ca.square().mean(0).sqrt()/z.square().mean(0).sqrt().clamp_min(1e-24)
    votes=(role[0]-role[1])/(role[0]+role[1]).clamp_min(1e-30)
    grad=(unit(u[::2])*unit(u[1::2])).sum(-1)
    norm=u.square().sum((0,2))
    cluster=t.cat([ar(64)[:,None],nb(net)],1)
    aggregate=u[:,cluster].sum(2)
    total=aggregate.square().sum((0,2))
    ratio=total/norm[cluster].sum(1).clamp_min(1e-50)
    leader=cluster[ar(64),norm[cluster].argmax(1)]
    return dict(F=f,W=f*raw,angle=raw,G=net,mean=avg,noPC=drop,shuffle=graph(shuffled.transpose(0,1)),adjusted=adjusted,
        energy=norm,scale=z.square().mean(0),role=role,votes=votes,conflict=grad.mean(0),coherence=ratio,leader=leader,
        G0=graph(u[::2].transpose(0,1)),G1=graph(u[1::2].transpose(0,1)))
def decision(a,b):
    x=a["F"];y=a["G"]
    upper=t.triu(t.ones_like(x,dtype=t.bool),diagonal=1)
    stable=x>.2;neg=y<-.05
    votes=lambda z:(z["votes"][:,None]-z["votes"][None,:]).abs()
    good=upper&stable&neg
    verify=upper&(b["F"]>.2)&(b["G"]<-.05)
    opposite=upper&(x.abs()<.1)&(y>.05)
    ok=opposite&(b["F"].abs()<.1)&(b["G"]>.05)
    num=overlap(x,y).mean()
    # Conditional permutation of negative status within activity, energy and angle strata.
    amp=rank(a["scale"]).long()//16
    energy=rank(a["energy"]).long()//32
    bins=(amp[:,None]+amp)*20+(energy[:,None]+energy)*5+(a["angle"]>0).long()
    z=(t.unique(bins)[:,None,None]==bins)&upper
    control=((z&stable).sum((1,2))*(z&neg).sum((1,2))/z.sum((1,2)).clamp_min(1)).sum()
    basis=lambda m:t.linalg.eigh(m).eigenvectors[:,-8:]
    def ang(m,q):
        return t.linalg.svdvals(basis(m).T@basis(q)).clamp(0,1).acos()*180/t.pi
    return dict(opp=good.sum(),repeated=(good&verify).sum(),expected=control,independent=opposite.sum(),repIndependent=ok.sum(),
        aligned=[(upper&(x*s>.2)&(y*q>.05)).sum() for s in (1,-1) for q in (1,-1)],
        held=[(upper&(x*s>.2)&(y*q>.05)&(b["F"]*s>.2)&(b["G"]*q>.05)).sum() for s in (1,-1) for q in (1,-1)],
        reliability=[corr(a[n][upper],b[n][upper]) for n in ("F","W","G")],
        neighbor=num,corrected=(num-8/63)/(1-8/63),coherence=quant(a["coherence"]),leader=(a["leader"]==b["leader"]).sum(),
        edges={q:overlap(y,a[q]).mean() for q in ("W","mean","noPC","shuffle","adjusted","G0","G1")},
        transfer=overlap(a["G0"],b["G1"]).mean(),angles=ang(x,y),persistence=[overlap(a[n],b[n]).mean() for n in ("F","G")],
        polarity=quant(a["conflict"]),interaction=quant(a["role"][2]))
def compare(w,l,z,score):
    c,loss,_,_=capture(w,z,[l])
    ix=slots(l,64)
    act,writer,u=vectors(w,c[l],l,ix)
    p=profiles(act,writer,u,loss[:,0])
    d=axes(act)
    written=d@writer
    def angle(v):return quant((unit(v[:,0])*unit(v[:,1])).sum(-1))
    p["cueAngle"]=t.stack([angle(d),angle(written)])
    return p
def forecast(a,b):
    turnover=overlap(a["F"],b["F"])-overlap(a["G"],b["G"])
    seed=turnover.argsort(descending=True)[:8]
    return dict(seed=seed,back=nb(b["G"])[seed,0],front=nb(b["F"])[seed,0],rand=at(64,11121)[:8],
                frontTurnover=turnover.argsort()[:8],task=b["role"][:2,seed].argmax(0))
def inspect(w,z):
    d=stats(forward(w,z)["logits"],z)
    a=d[:,1].view(-1,4,2)
    return dict(correct=(a>.0002).double().mean((0,1)),critical=(a[:,1:3]>.0002).double().mean((0,1)),
        paired=(a>.0002).all(1).sum(0),margin=a.mean((0,1)),loss=d[:,0].view(-1,4,2).mean((0,1)))
def run(s):
    lex=h.doc("tokenizer")["model"]
    base,hold=[dual(lex,q) for q in (0,1)]
    more={m:dual(lex,1,mode=m) for m in ("solo","reverse","null","nuisance")}
    packet={};report={}
    for k in h.dates:
        w=weights(k)
        err=check(w,subset(base,ar(32)))
        data={};report[k]=dict(error=err,accuracy={v:inspect(w,z) for v,z in dict(dual=hold,**more).items()})
        for l in (2,8):
            current=[compare(w,l,z,None) for z in (base,hold)]
            data[l]=current[0]
            report[k][l]=decision(*current)
            report[k][l]["cueAngle"]=current[1]["cueAngle"]
            if k==12000:
                data[l]["forecast"]=forecast(packet[6480][l],data[l])
                report[k][l]["forecast"]=data[l]["forecast"]
            emit("COMM",[k,l,report[k][l]])
        packet[k]=data
    return report,packet

