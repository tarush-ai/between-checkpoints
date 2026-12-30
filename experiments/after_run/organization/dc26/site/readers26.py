from instruments26 import *
def mask(l):
    u=T(json.loads((SITE.parent/'action-bank.json').read_bytes())['addresses'][l]['ids'],I)
    assert (u//1536==l).all() and visible()[l,u%1536].all()
    return u%1536
def block(x):
    x=x.view(3,768,-1)
    mu=x[:,:256].mean(1,True)
    sd=x[:,:256].std(1,keepdim=True).clamp_min(1e-7)
    return (x-mu)/sd
def trained(x,y):
    # Explicitly restrict training inputs, including all normalization.
    a=x[:,:256].double()
    m=a.mean(1,True);s=a.std(1,keepdim=True).clamp_min(1e-7)
    a=(a-m)/s
    mean=y.mean(1,True)
    gram=a@a.mT
    coef=t.linalg.solve(gram+t.eye(256,device=D,dtype=F)*(.25*a.shape[-1]),y-mean)
    return m,s,mean,a.mT@coef
def apply(x,d):
    return (x.double()-d[0])/d[1]@d[3]+d[2]
def build(w,l,c,p,data,xfit,zfit,contexts,j,cache):
    # Query-facing side only. data contains training targets for 256 requests per task.
    prod={};tim={};width={};v=hidden(c,l);n=p['n']
    def raw(name,d,time0):
        a=d.view(3,n,2).double()
        prod[name]=t.cat([a,a],-1)
        tim[name]=tick()-time0;width[name]=2
    def ridge(name,d,time0,y=data):
        a=d.reshape(3,n,-1).float()
        model=trained(a,y)
        prod[name]=apply(a,model)
        width[name]=a.shape[-1];tim[name]=tick()-time0
        return model
    def carry(name,a):
        if j==0:cache[name]=a
        return cache[name]
    def calibrated(name,d,now):
        raw(name,d,now)
        ridge(name+'Fit',d,tick())
    now=tick()
    raw('prefix',v.new_zeros(len(v),2),now)
    raw('coin',t.rand((len(v),2),device=D,generator=gen(261314)),tick())
    now=tick()
    idx=mask(l)
    a=c.prod[l][:,idx]
    ridge('products',a,now)
    now=tick()
    write=nn.linear(a,params(w,l)[0][:,idx])
    g=menu(write,w,p)
    raw('writeLens',g,now)
    ridge('writes',t.cat([write,g],1),tick())
    now=tick()
    probe= ridge('residual',v,now)
    now=tick()
    fixed=carry('probe',probe)
    prod['frozenProbe']=apply(v.view(3,n,-1),fixed)
    tim['frozenProbe']=tick()-now;width['frozenProbe']=384
    now=tick()
    # Same access to the residual and option identities for each of the next readouts.
    r=menu(v,w,p)
    features=t.cat([v,r],1)
    ridge('linear',features,now)
    now=tick()
    B=t.randn((386,512),device=D,generator=gen(26217))
    nonlinear=nn.gelu(block(features)@B/386**.5)
    ridge('nonlinear',t.cat([nonlinear,block(r)],2),now)
    ridge('shuffled',features,tick(),data[:,at(256,2612)])
    now=tick()
    att=mass(c,l,p)
    raw('attention',att.mean(1),now)
    ridge('attentionFit',att.flatten(1),tick())
    now=tick()
    clean=menu(c.clean,w,p)
    calibrated('logits',clean,now)
    now=tick()
    ident=menu(norm(v,w['ln_f.weight']),w,p)
    calibrated('identity',ident,now)
    now=tick()
    tuned=affine(xfit,zfit)
    tfit=tick()-now
    now=tick()
    zz=menu(translate(tuned,v),w,p)
    calibrated('tuned',zz,now)
    now=tick()
    raw('frozenTuned',menu(translate(carry('tuned',tuned),v),w,p),now)
    jtms=[];js=[]
    for i,z in enumerate(contexts):
        now=tick();lens=jt(z,l);jtms.append(tick()-now)
        name='J'+str(i)
        now=tick()
        score=menu(translate(lens,v),w,p)
        raw(name,score,now)
        js.append(score)
        now=tick()
        raw('frozen'+name,menu(translate(carry(name,lens),v),w,p),now)
        if i==0:
            ridge('JFit',score,tick())
            for k in (5,20):
                if j%k==0:cache['lens'+str(k)]=lens
                now=tick()
                raw('Jstep'+str(k),menu(translate(cache['lens'+str(k)],v),w,p),now)
    slopes,half,dtime=derivatives(c,l,p)
    dd=slopes[0].flatten(1).float()
    raw('jacobian',slopes[0].diagonal(dim1=1,dim2=2),tick())
    ridge('jacobianFit',dd,tick())
    val=v.view(3,n,-1)[:,256:512].reshape(-1,384)
    best,first,curve,ft=fit(xfit,val)
    warm={}
    for k in (1,5,20):
        tag='warm'+str(k)
        if j==0:cache[tag]=best
        elif j%k==0:
            b,_,u,s=fit(xfit,val,cache[tag],epochs=2)
            cache[tag]=b;warm[k]=[u,s]
        if j%k==0:cache['cold'+str(k)]=best
    carry('frozenSAE',best)
    def auto(tag,f,seed=0):
        now=tick()
        z,u=encode(tuple(x[seed] if x.ndim>=3 else x for x in f),v)
        g=menu(u,w,p)
        raw(tag+'Lens',g,now)
        model=ridge(tag,t.cat([z,g],1),tick())
        return z,g,model
    z,sg,mdl=auto('SAE',best)
    for k in (1,2):auto('seed'+str(k),best,k)
    auto('epoch1',first)
    for tag in ('warm1','warm5','warm20','cold5','cold20','frozenSAE'):
        lat,gg,m=auto(tag,cache[tag])
        if tag=='frozenSAE':
            now=tick()
            prod['frozenBoth']=apply(t.cat([lat,gg],1).view(3,n,-1),carry('both',m))
            tim['frozenBoth']=tick()-now;width['frozenBoth']=1538
    ridge('hybrid',t.cat([att.flatten(1),clean,dd,sg,g,ident,zz,js[0]],-1),tick())
    ridge('nativePair',g,tick())
    ridge('doseNorm',t.stack([a.norm(dim=1),write.norm(dim=1)],1),tick())
    return prod,dict(time=tim,width=width,affine=tfit,J=jtms,gradient=dtime,fit=ft,curve=curve,warm=warm),slopes,half,best
