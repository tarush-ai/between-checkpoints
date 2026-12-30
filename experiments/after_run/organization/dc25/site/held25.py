from cue25 import *
def summary(z,sg,matched,mult=4):
    # [site, panel, source, metric]
    mu=z.mean(2);rad=mult*z.std(2)/(z.size(2)**.5)
    clean=z[:,:,:,5:7]
    acc=(clean>0).double().mean(2)
    good=((mu[:,:,5:7]-rad[:,:,5:7]>.275)&(acc>=.75)).all(-1)
    lo=mu[:,:,:5]*sg[:,None,None]-rad[:,:,:5]
    placebo=mu[:,:,7].abs()+rad[:,:,7]
    signal=(lo[:,:,:3].amin(-1)>.02)&(lo[:,:,3:5].amin(-1)>.002)&(lo[:,:,1:3].amin(-1)>placebo)
    return dict(mean=mu,radius=rad,clean=good,acc=acc,passed=signal&good&matched[:,None])
def run(item):
    fixed=prior('cue')
    bins=h.doc('receiptcue')['groups']
    all_rows=[];units=[];controls=[];bank={};history=[]
    for d,q in fixed.items():
        ids=q['trio'][:,0]
        sg=q['sign'];match=q['residual'].abs().amax(1)<=.7
        take=[x for x in bins if x['lag']==d]
        never=~prior('census')['ever'][ids]
        for day in [9600,19200,29052]:
            w=weights(day)
            panels=[]
            for split in [1,2]:
                p,sham=prompts(d,split)
                raw=profile(w,p,q['trio'],True)
                wrong=profile(w,sham,q['trio'],False)
                panels.append(t.cat([raw[:,:,:7],wrong[:,:,:1],raw[:,:,7:]],2))
            z=t.stack(panels,1)
            rep=summary(z,sg,match)
            point=summary(z,sg,match,0)
            test=rep['passed'].all(1)
            mt=summary(z,sg,match,5.5)['passed'].all(1)
            yes=point['passed'].all(1)
            m=z[:,:,:,:3]
            # 128 fixed anchors and two disjoint 128-family complements.
            swapped=t.cat([m[:,0,:128],m[:,1,128:]],1)
            rev=swapped.mean(1)*sg[:,None];one=m[:,0].mean(1)*sg[:,None]
            shift=(one-rev).abs().amax(1)
            exceed=one.amin(1)>.02;after=rev.amin(1)>.02
            clean=rep['clean'].all(1)
            controls.append(dict(lag=d,day=day,n=len(match),matched=match.sum(),eligible=(match&clean).sum(),wins=rep['acc'][0],mean=rep['mean'][0,:,5:7],
                 failed=(~match).sum(),strict=test.sum(),never_strict=(never&test).sum(),point=yes.sum(),never_point=(never&yes).sum(),
                 family=mt.sum(),crossover_change=quant(shift),switched=((exceed!=after)&match&clean).sum(),fixed=exceed.sum(),rotated=after.sum()))
            history.append(dict(lag=d,day=day,addresses=ids,passes=test,direction=sg,damage=rep['mean'][:,:,0],tv=rep['mean'][:,:,8],dose=rep['mean'][:,:,9]))
            for label in sorted({x['arm'] for x in take}):
                peers=[x for x in take if x['arm']==label and (x['third']==-1 or x['third']==[9600,19200,29052].index(day))]
                if not peers:continue
                ix=T([x['index'] for x in peers],I)
                assert t.equal(ids[ix],T([x['address'] for x in peers],I))
                support=match[ix]&clean[ix]
                all_rows.append(dict(day=day,arm=label,lag=d,n=len(ix),eligible=support.sum(),point=yes[ix].sum(),pass4=test[ix].sum(),pass55=mt[ix].sum(),
                     missed=never[ix].sum(),missed_pass=(test[ix]&never[ix]).sum(),native_abs=rep['mean'][ix,:,0].abs().mean(),tv=rep['mean'][ix,:,8].mean()))
            if day==29052:
                bank[d]=z[:,:,:,:8].float().contiguous()
                for i,adr in enumerate(ids.tolist()):
                    units.append(dict(adr=adr,lag=d,ever=~never[i],matched=match[i],eligible=match[i]&clean[i],point=yes[i],strict=test[i],corrected=mt[i],
                       mean=rep['mean'][i],radius=rep['radius'][i],direction=sg[i],passes=rep['passed'][i]))
            del w
            print('held',day,d,pack(controls[-1]),flush=True)
    return dict(cells=all_rows,units=units,gates=controls,history=history),bank
