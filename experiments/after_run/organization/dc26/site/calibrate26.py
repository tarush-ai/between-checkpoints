from readers26 import *
def run(item):
    bank=prior('bank')
    p=prompts(bank,[1,2,0]); y=p['y']
    rows=[]
    for day in item['models']:
        w=physical(day)
        c=End(w,p['x']);sp=End(w,p['spare'])
        co=corpus_context(w,bank);target,xfit=extract(w,bank)
        for l in hooks:
            out,err=oracle(w,p,l,c,sp,1.28)
            data=t.cat([nn.one_hot(y,2),labels(out)[0][:,:2]],1).view(3,768,4)[:,:256].clone()
            a,tm,d,hf,model=build(w,l,c,p,data,xfit[l],target,co,0,{})
            tm['quality']=fidelity(c,l,p,model)
            assert t.stack(list(a.values())).isfinite().all()
            rows.append(dict(k=day,l=l,err=err,metrics=tm,clean=competence(out,y)))
            print('fit',day,l,tm['fit'],flush=True)
    return dict(rows=rows)
