from score26 import *
def sweep(states,bank,cfg,dev=False):
    start=tick()
    p=prompts(bank,[1,2,0] if dev else [1,2,3])
    rows=[];traces={l:[] for l in hooks}
    caches={l:{} for l in hooks}
    prev={l:None for l in hooks}
    for j,(day,w) in enumerate(states.items()):
        now=tick()
        c=End(w,p['x'])
        forward=tick()-now
        now=tick()
        spare=End(w,p['spare'])
        extra=tick()-now
        now=tick()
        target,xfit=extract(w,bank)
        extraction=tick()-now
        now=tick()
        contexts=corpus_context(w,bank)
        jcontext=tick()-now
        for l in hooks:
            now=tick()
            out,err=oracle(w,p,l,c,spare,1.28)
            to=tick()-now
            data=t.cat([nn.one_hot(p['y'],2),labels(out)[0][:,:2]],1).view(3,768,4)[:,:256].clone()
            # No hidden outcomes in the query-facing map, including the spare target.
            query={k:p[k] for k in ['x','menu','where','n']}
            q,tm,d,hf,model=build(w,l,c,query,data,xfit[l],target,contexts,j,caches[l])
            tm['quality']=fidelity(c,l,p,model)
            rec,z,prev[l],methods=evaluate(p,out,q,prev[l],d,hf)
            if rows:assert methods==order
            else:order=methods;dims=tm['width']
            del tm['width']
            rec.update(day=day,l=l,timing=tm,check=err,oracle_s=to,common=[forward,extra,extraction,jcontext])
            traces[l].append(z)
            rows.append(rec)
        del contexts,c,spare,target,xfit
        print('window',day,tick()-start,t.cuda.max_memory_allocated(),flush=True)
    history=[trace_report(traces[l],order,min(states)) for l in hooks]
    return dict(start=min(states),order=order,rows=rows,traces=history,width=dims,fields=fields,elapsed=tick()-start)
