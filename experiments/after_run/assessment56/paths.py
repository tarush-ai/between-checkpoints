from lib import *
a,b,target,foil=lists(301817,256)
host=arr('fresh').long()[384:512]
def path(w):
    ids=t.cat([a,b])
    start=layers(w,w['wte.weight'][ids],0,5)
    x,n,h,q,k,*_=oracle.block(w,5,start,record=True)
    def match(y,j):
        out,n1,h1,q1,k1,*_=oracle.block(w,6,y,record=True)
        return ((q1[:,j,-1:]*k1[:,j]).sum(-1)/32**.5).softmax(-1)[:,13]
    res={}
    for sender,j in [(10,11),(8,8)]:
        base=match(x,j)
        mass=((q[:256,sender,13:14]*k[:256,sender,:14]).sum(-1)/32**.5).softmax(-1)
        sl=slice(sender*32,sender*32+32)
        v=F.linear(oracle.rms(start[:256,:13])*W(w,5,'attn_norm'),W(w,5,'att_proj')[768:][sl])
        losses=[]
        for lag in (1,2,3):
            p=13-lag
            d=(v[A(256)^1,p]-v[:,p])*mass[:,p,None]
            y=x[:256].clone()
            y[:,13]=ffn(w,5,h[:256,13]+F.linear(d,W(w,5,'attn_out')[:,sl]))
            losses.append(base[:256]-match(y,j))
        vals=t.stack([base[:256]-base[256:],mass[:,12],*losses,losses[0]-losses[1],losses[0]-losses[2]],1)
        res[j]=ci(vals.reshape(128,2,-1).mean(1),3)
    return res
def pos(w):
    # Same suffix, multiple contents. Select high/low on independent hosts.
    sites=[(2,1351),(6,1198)]
    vals=[]
    for p in (4,8,16,32,64,96):
        z=t.cat([host[:,:p-3],host[:,-4:]],1).repeat(6,1,1)
        z[1,:,0]=50279;z[2,:,-5]=50279;z[3,:,-5]=15
        z[4,:,:-4]=z[4,:,:-4].flip(1);z[5]=z[5,:,-1:].expand_as(z[5]).clone()
        x=w['wte.weight'][z.flatten(0,1)]
        saved=[]
        for i in range(7):
            x,n,*_=oracle.block(w,i,x,record=True)
            for l,u in sites:
                if l==i and mask[l,u]:saved.append(n[:,-1,u].clone())
        vals.append(t.stack(saved,-1).view(6,128,-1))
    y=t.stack(vals,-1)
    mu=y[0,:32].mean(0);test=y[:,32:]
    dif=(test[:,:,A(len(mu)),mu.argmax(-1)]-test[:,:,A(len(mu)),mu.argmin(-1)])
    center=lambda a:a-a.mean(-1,keepdim=True)
    return dict(sites=[f'{i}.{u}' for i,u in sites if mask[i,u]],diff=ci(dif.transpose(0,1),3),means=test.mean(1),rho=F.cosine_similarity(center(test.mean(1)),center(mu)[None],dim=-1))
run(lambda k,w:dict(route=path(w),position=pos(w)))
