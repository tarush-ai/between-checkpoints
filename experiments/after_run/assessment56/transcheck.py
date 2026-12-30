from history import *
x=History(merged('trans'))
y=History(merged('language'))
sel=t.isin(y.k,x.k)
a=x.V('summary',0,'mean')
b=x.V('summary',1,'mean')
def compare(i,v):
    foil=y.V('translation',i,'foil')[sel,:,0]
    gap=y.V('translation',i,'gap')[sel,:,0]
    hit=y.V('translation',i,'translation')[sel]
    return t.stack([(foil-v[:,:,i,6,0]).abs().max(),(gap-v[:,:,i,7,0]).abs().max(),(hit-v[:,:,i,4,0]).abs().max()])
p=x.V('by_pair') if False else T(src('trans')['states']['29052']['by_pair']).double()
def group(z):
    n=len(z)
    if n<2:return dict(n=n)
    f=z[:,6]
    return dict(n=n,wins=(f>0).sum(),delta=ci(f,2.1),rank=z[:,9].quantile(.5),copy=z[:,1].sum())
end=[];census=[]
for i,v in enumerate([a,b]):
    result=[]
    for side in range(2):
        l=[]
        for f in range(3):
            z=p[i,:,side,f]
            same=z[:,14]==z[:,16]
            l.append(dict(full=group(z),same_length=group(z[same]),single=group(z[z[:,14]==1]),multi=group(z[z[:,14]>1]),matched=group(z[z[:,19]==1]),
                length_control=ci(z[:,8],2.04),top10=z[:,10].sum(),top100=z[:,11].sum(),exact=z[:,0].sum(),quoted=z[:,2].sum(),shared=z[:,18].sum(),
                token_lengths=t.bincount(z[:,14].long()),foil_lengths=t.bincount(z[:,16].long()),copy_lengths=t.bincount(z[:,15].long())))
        result.append(l)
    end.append(result)
    census.append(dict(original=x.test((v[:,:,i,0,0]>=.1).all(1)&(v[:,:,i,6,1]>0).all(1)),peak_exact=v[:,:,i,0,0].amax(0),peak_copy=v[:,:,i,1,0].amax(0),foil_pass=(v[:,:,i,6,1]>0).sum(0),check=compare(i,v)))
save(**{'transcheck.json':packout(dict(endpoint=end,course=census))})
