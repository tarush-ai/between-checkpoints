from action26 import *
def run(item):
    bank=prior('bank')
    p=prompts(bank,[0])
    rows=[]
    for k in item['models']:
        w=physical(k)
        c=End(w,p['x']);q=End(w,p['spare'])
        for l in hooks:
            for scale in (.32,1.28,5.12):
                out,err=oracle(w,p,l,c,q,scale)
                y=p['y'];j=ar(len(y))
                a=out[j,y];b=out[j,1-y]
                m=t.stack([a[:,0],b[:,0],a[:,1],a[:,2],a[:,3],(a[:,2]<=.0005).double(),
                      ((a[:,0]>.001)&(a[:,1]>.02)&(a[:,2]<=.0005)).double(),
                      ((a[:,0]<-.001)&(a[:,1]<-.02)).double()],1).reshape(3,-1,8)
                rows.append(dict(k=k,l=l,dose=scale,err=err,clean=competence(out,y),mean=m.mean(1),se=m.std(1)/16))
            print('development',k,l,flush=True)
        del c,q,w
    return dict(rows=rows)
