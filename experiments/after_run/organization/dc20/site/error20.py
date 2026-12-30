from fast17 import *
def run(item):
    sys.path.insert(0,str(Path.cwd()))
    import check02 as ck
    parents=[]
    for k in item["models"]:
        w=physical(k)
        x,m=batch(k+1)
        ck.check(k+1,dict(input=ck.digest(x),mask=ck.digest(m[:,0])),h.doc('record'+str(k+1)))
        x=x[m[:,0]][:24,:129]
        z,_=passnet(w,x[:,:-1],grad=False)
        a=z.flatten(0,1).double()
        y=x[:,1:].flatten()
        scores=[]
        for ix in ar(len(a)).split(384):
            p=(a[ix]@w['ff_out.weight'].double().T).softmax(1)
            b=p.gather(1,y[ix,None]).squeeze(1)
            ce=-b.log()
            p[ar(len(ix)),y[ix]]=0
            hhi=(p.square().sum(1)/(1-b).clamp_min(1e-15).square())
            p[ar(len(ix)),y[ix]]=b-1
            energy=p.square().sum(1).sqrt()
            read=(p@w['ff_out.weight'].double()).norm(dim=1)
            outer=energy*a[ix].norm(dim=1)
            scores.append(t.stack([ce,hhi,energy,read,outer],1))
        s=t.cat(scores)
        # Pair high and low concentration positions without same row, one-to-one rank pairing within ordered bins.
        results=[]
        for j in [0,2,4]:
            order=s[:,j].argsort()
            a=order.view(-1,16)
            aligned=a.gather(1,s[a,1].argsort(1))
            lo,hi=aligned[:,:8].flatten(),aligned[:,8:].flip(1).flatten()
            ok=(hi//128!=lo//128)&(s[lo,j]>1e-4)&(s[hi,j]<1.05*s[lo,j])&(s[lo,j]<1.05*s[hi,j])
            ok&=(s[hi,1]>s[lo,1]+.05)
            if not ok.any():results.append(None);continue
            gap=s[hi[ok]]-s[lo[ok]]
            results.append(dict(n=ok.sum(),contrast=gap.mean(0),fraction=(gap>0).double().mean(0)))
        parents.append(dict(k=k,total=len(s),cells=results))
        print('ENERGY',k,flush=True)
    return dict(parents=parents),None
