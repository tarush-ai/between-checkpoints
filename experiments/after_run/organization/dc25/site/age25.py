from held25 import *
def extras(w,p,trios):
    c=End(w,p['x']);n=len(p['target']);rows=[]
    for l in range(16):
        ix=trios[:,0]//1536==l
        if not ix.any():continue
        u=trios[ix,0]%1536
        z=t.cat([c.clean[None],c.remove(l,u)])
        answer=t.cat([p['target'],p['foil']])
        score=[];acc=[]
        for block in ar(2*n).split(64):
            log=nn.linear(z[:,block],w['ff_out.weight']).double()
            gold=log[:,ar(len(block)),answer[block]]
            score.append(gold-log.logsumexp(-1))
            acc.append(log.argmax(2)==answer[block])
        prob=t.cat(score,1)
        wins=t.cat(acc,1).double()
        delta=(prob[0]-prob[1:]).reshape(len(u),2,n).mean(1)
        rows.append(t.stack([delta.mean(1),delta.std(1)/n**.5,wins[0].mean().expand(len(u)),wins[1:].mean(1)],1))
    return t.cat(rows)
def match_error(w,lag,trio):
    c=End(w,prompts(lag,0)[0]['x'])
    cells=[]
    for r in trio.tolist():
        l=r[0]//1536
        ix=T(r[:2],I)%1536
        v=c.prod[l][:,ix].double()
        cfg=t.stack([v.abs().mean(0),v.std(0),params(w,l)[0][:,ix].double().norm(dim=0)],1)
        cells.append(cfg.clamp_min(1e-10).log().diff(dim=0).abs().max())
    return t.stack(cells)
def run(item):
    pop=prior('population')
    rows=sorted([r for r in h.doc('receiptpopulation')['examples'] if r['strict']],key=lambda y:y['address'])
    assert len(rows)==26
    trio=T([[r['address'],r['match'],r['random']] for r in rows],I)
    sg=T([r['strict'] for r in rows])
    never=T([r['never'] for r in rows],t.bool)
    calendar=[];examples=[]
    for k in item['models']:
        w=weights(k)
        for lag in ([20,12,32] if k==29052 else [20]):
            err=match_error(w,lag,trio)
            value=[];info=[];response=[]
            for split in ([7,8] if lag==20 else [9,10]):
                p,q=prompts(lag,split)
                a=profile(w,p,trio);b=profile(w,q,trio,False)
                response.append((a[:,:,10:]-b[:,:,10:]).mean(-1))
                value.append(t.cat([a[:,:,:7],b[:,:,:1],a[:,:,7:]],2))
                info.append(extras(w,p,trio))
            z=t.stack(value,1);other=t.stack(info,1);amp=t.stack(response,1)
            rep=summary(z,sg,err<=.7,5.5);success=rep['passed'].all(1)
            calendar.append(dict(day=k,lag=lag,n=len(rows),matched=(err<=.7).sum(),competent=rep['clean'].all(),
                positive=success.sum(),never_pass=(success&never).sum(),eligible=((err<=.7)&rep['clean'].all(1)).sum()))
            for i,r in enumerate(rows):
                examples.append(dict(day=k,lag=lag,u=r['address'],never=r['never'],sign=r['strict'],matched_error=err[i],pass55=success[i],competent=rep['clean'][i].all(),
                    means=rep['mean'][i],radius=rep['radius'][i],intact_logp=other[i],cue_response=amp[i].mean(1),cue_se=amp[i].std(1)/16))
        print(k,pack(calendar[-1]),flush=True)
        del w
    return dict(calendar=calendar,traces=examples)
