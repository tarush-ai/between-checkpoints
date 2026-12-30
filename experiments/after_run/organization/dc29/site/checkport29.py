from port29 import *
def run(item):
    w={k:v.double() for k,v in physical(29052).items()}
    reviews=[];ref=receipt('cap')
    for j in [1,2]:
        b=next(x for x in ref['rows'] if x['k']==29052 and x['split']==j)
        for n in [1,2,3]:
            group=cycle(j)[:,:n] if n>1 else ar(385)[:,None]
            x,s=inputs(group,12 if j==1 else 8,291350+10*j+n if n>1 else 291300+j)
            z=[]
            for batch in x.flatten(0,1).split(96):
                y,_=passnet(w,batch,grad=False,explicit=True)
                z.append(y[:,-1].clone())
            O=w['ff_out.weight'][code()[group]]
            r=t.einsum('nid,njad->nija',t.cat(z).view(len(group),-1,384),O)
            d=(r[...,0]-r[...,1])*s
            ok=(d>.02).all((1,2))
            target=b['solo'] if n==1 else b['mixtures'][n-2]['native']
            bad=(d<=.02).nonzero()
            example={}
            if len(bad):
                a,p,u=bad[0]
                example=dict(edge=a,assignment=p,slot=u,ids=group[a],margin=d[a,p,u])
            # A strict 2-way contrast can still be highly diagnostic on average.
            reviews.append(dict(split=j,n=n,correct=ok.sum(),target=target,agree=ok.sum()==target,
                 near=(d-.02).abs().min(),counterexample=example,all_bits=(d>.02).sum(),den=d.numel(),
                 by_bit=(d>.02).sum((0,1)),never=(d<=.02).all(1).sum(0)))
    return dict(rows=reviews)
