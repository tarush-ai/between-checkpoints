"""Independent all-address adjudication, full prefix confirmation on new families."""
from cue25 import *
def full(w,p,row,extra=True):
    n=len(p['sign']);out=[]
    for sl in ar(2*n).split(128):
        x=p['x'][sl];v,marks=passnet(w,x,grad=False,explicit=True)
        def read(z):
            f=nn.linear(z[:,-1],w['ff_out.weight']).double()
            return f[ar(len(sl)),p['target'][sl%n]]-f[ar(len(sl)),p['foil'][sl%n]]
        values=[read(v)]
        l,u=divmod(row[0],1536);m=row[1]%1536
        prod=marks[l][2][:,-1]
        dose=prod[:,u].abs()*params(w,l)[0][:,u].norm()
        coef=prod[:,m].sign()*dose/params(w,l)[0][:,m].norm()
        for j in [u,m,row[2]%1536]+([-1] if extra else []):
            def edit(k,which,y):
                if k!=l or which!='prod':return y
                y=y.clone()
                if j==-1:y[:,-1,m]-=coef
                else:y[:,-1,j]=0
                return y
            z,_=passnet(w,x,edit,False,True)
            values.append(read(z))
        out.append(t.stack(values))
    v=t.cat(out,1)
    loss=v[0]-v[1:]
    avg=(loss[:,:n]-loss[:,n:])/2
    return t.stack([avg[0],avg[0]-avg[1],avg[0]-avg[2],loss[0,:n],-loss[0,n:],v[0,:n],-v[0,n:]]+([avg[0]-avg[3]] if extra else []),1)
def run(item):
    w=weights(29052)
    pop=prior('population');frame=prior('census')
    addr=[];picked=[];trios=[];rms=[];sign=[];match=[];maximal=[];fails=[]
    for l,r in pop.items():
        x=r['mu'];rad=5.5*r['se']
        lo=x-rad;hi=x+rad
        def check(m):
            return ((m[:,:,:3]>.02).all(-1)&(m[:,:,3:5]>.002).all(-1)&(m[:,:,1:3]>hi[:,:,5:6]).all(-1)&(m[:,:,1:3]>-lo[:,:,5:6]).all(-1)).all(1)
        v=(check(lo).long()-check(-hi).long())*(r['err']<=.7)
        assert t.equal(v,r['decision'])
        ids=r['ids'];trio=t.stack([ids,ids[r['near']],ids[r['random']]],1)
        addr.append(ids);trios.append(trio);sign.append(v);match.append(r['err'])
        maximal.append(x[:,:,0].abs().amin(1))
        for k in (r['err']>.7).nonzero().flatten().tolist():fails.append(dict(address=ids[k],effect=x[k,:,0],distance=r['err'][k],never=~frame['ever'][ids[k]]))
    ids=t.cat(addr);trio=t.cat(trios);sg=t.cat(sign);err=t.cat(match)
    assert t.equal(ids,visible().flatten().nonzero().flatten())
    never=~frame['ever'][ids]
    high=t.cat(maximal).masked_fill(~never,-1).argmax()
    take=(sg!=0)|(ar(len(ids))==high)
    ix=take.nonzero().flatten()
    p=prompts(20,5)[0]
    p0={k:(v[t.cat([ar(12),256+ar(12)])] if k=='x' else v[:12]) for k,v in p.items()}
    c=End(w,p0['x']);ref=profile(w,p0,trio[ix])
    discrepancies=[]
    for i,j in enumerate(ix.tolist()):
        direct=full(w,p0,trio[j].tolist(),False)
        discrepancies.append((direct-ref[i,:,:7]).abs().max())
    assert t.stack(discrepancies).max()<.0005
    count=[];episodes=[];last=[]
    for task in range(5):
        q=t.frombuffer(bytearray(h.raw('runs'+str(task))),dtype=t.int32).cuda().view(-1,6).long()
        u,a,b=q[:,:3].T
        count.append(t.bincount(u,minlength=24576)[ids])
        episodes.append(t.bincount(u[b-a>1],minlength=24576)[ids])
        last.append(t.bincount(u[b==29052],minlength=24576)[ids])
    count=t.stack(count,1);episodes=t.stack(episodes,1);last=t.stack(last,1)
    assert t.equal(count.sum(1)==0,never)
    rows=[];allcases=[]
    for j in ix.tolist():
        allcases.append(dict(address=ids[j],sign=sg[j],prior_hits=count[j],episodes=episodes[j],terminal=last[j],never=never[j]))
        if not never[j]:continue
        for part in (7,8):
            p,q=prompts(20,part)
            raw=full(w,p,trio[j].tolist())
            sham=full(w,q,trio[j].tolist(),False)
            mu=raw.mean(0);se=raw.std(0)/16
            direction=sg[j]
            low=direction*mu-5.5*se
            clean=(mu[5:7]-5.5*se[5:7]>.275).all()&((raw[:,5:7]>0).double().mean(0)>=.75).all()
            limit=sham[:,0].mean().abs()+5.5*sham[:,0].std()/16
            passed=clean&(direction!=0)&(err[j]<=.7)&(low[:3]>.02).all()&(low[3:5]>.002).all()&(low[1:3]>limit).all()
            rows.append(dict(address=ids[j],part=part,match=trio[j,1],random=trio[j,2],sign=direction,mean=mu,se=se,wrong_key_upper=limit,
                        qualified=clean,passed=passed,equal_norm=low[7]>.02,distance=err[j]))
    return dict(confirmed=rows,positive=allcases,unmatched=fails,oracle=t.stack(discrepancies),never=never.sum(),support=(err<=.7).sum(),
        unsupported_never=((err>.7)&never).sum(),count=(sg!=0).sum(),never_positive=(never&(sg!=0)).sum(),strongest=ids[high])
