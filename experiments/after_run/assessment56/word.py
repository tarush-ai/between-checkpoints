from lib import *
fresh=arr('fresh').long()
repl=arr('repl').long()
lex=src('lex');ids={q:j for j,q in enumerate(src('vocab'))}
pairs=I(lex['previous']['pairs'])
units=I([408,390])
assert mask[1,units].all()
def contrast(w):
    base=fresh[128:384,:32].clone()
    base[base[:,-2]==457,-2]=13
    q=base.clone();q[:,-2]=457
    def b1(xs):
        return oracle.block(w,1,oracle.block(w,0,w['wte.weight'][xs]),record=True)[1]
    p,c=b1(t.cat([q,base]))[:,-1,units].chunk(2)
    z=b1(repl[pairs.flatten()//63])[A(pairs.numel()),pairs.flatten()%63+1][:,units].view(-1,2,2)
    natural=z[:,0]-z[:,1]
    diff=p-c
    result=dict(paired=ci(diff,3),natural=ci(natural,3),n=len(pairs),direct_difference=ci(diff[:,1]-diff[:,0],3))
    for name,x in [('natural_null',natural),('paired_null',diff)]:
        signs=(t.randint(2,(10000,len(x)),generator=t.Generator(device=gpu).manual_seed(193),device=gpu)*2-1).float()
        result[name]=((signs@x>=x.sum(0)).sum(0)+1)/10001
    return result
selected=[]
for word,flat,sign,_ in src('choices'):
    i,u=divmod(flat,1536)
    for v,datum in lex[f'{word} {i}.{u}'].items():
        for l,j in [(i,u)]+([(0,675)] if word=='the' else []):
            if mask[l,j]:selected.append((ids[v],ids[datum['control']],l,j,sign,f'{v}|{l}.{j}'))
def lexical(w):
    result={}
    for start in range(0,len(selected),12):
        rows=selected[start:start+12]
        mat=I([r[:-1] for r in rows])
        b=fresh[:128,:16].repeat(len(rows)*2,1); b[:,-1]=mat[:,:2].flatten().repeat_interleave(128)
        x=w['wte.weight'][b]
        z=[]
        for i in range(2):
            x,n,*_=oracle.block(w,i,x,record=True);z.append(n[:,-1].clone())
        p=t.stack(z,1).view(len(rows),2,128,2,1536)
        vals=p[A(len(rows)),:,:,mat[:,2],mat[:,3]]
        d=(vals[:,0]-vals[:,1])*mat[:,4:5]
        c=ci(d.T,3.55);wins=(d>0).sum(1)
        for j,r in enumerate(rows):result[r[-1]]=[c[j],wins[j]]
    return result
nat=arr('nat')[64:320,:32].long()
def sink(w):
    x=layers(w,w['wte.weight'][nat],0,12)
    res={}
    for i,u in [(12,519),(13,576)]:
        x,n,*_=oracle.block(w,i,x,record=True)
        if not mask[i,u]:continue
        v=W(w,i,'ff_out').T; write=n[:,-1,u,None]*v[u]
        g=t.Generator(device=gpu).manual_seed(37)
        ix=t.randperm(1536,device=gpu,generator=g)
        alt=F.normalize(v[ix[mask[i,ix]&(ix!=u)][:16]])
        z=x[:,-1:]
        qin=t.cat([z,z-write[:,None],z-write.norm(dim=-1)[:,None,None]*alt],1)
        m=i+1;j=2
        q,k,val=W(w,m,'att_proj').chunk(3,0)
        h=oracle.rms(x)*W(w,m,'attn_norm')
        key=oracle.rope(F.linear(h,k).view(len(x),-1,12,32).transpose(1,2))[:,j]
        V=F.linear(h,val[64:96])
        Q=F.linear(oracle.rms(qin)*W(w,m,'attn_norm'),q[64:96])
        R=oracle.rope(Q[:,:,None,:].expand(-1,-1,x.shape[1],-1))[:,:,-1]
        probs=(R@key.transpose(1,2)/32**.5).softmax(-1)
        o=F.linear(probs@V,W(w,m,'attn_out')[:,64:96])
        zz=t.stack([probs[:,:,0],o.norm(dim=-1)],-1)
        res[i]=dict(raw=ci(zz[:,0]-zz[:,1],3),excess=ci(zz[:,2:].mean(1)-zz[:,1],3),err=(probs[:,0]@t.ones(x.shape[1],device=gpu)-1).abs().max())
    return res
out=src('out')
def readouts(w):
    ids=fresh[512:768,:63]
    x,n,*_=oracle.block(w,15,layers(w,w['wte.weight'][ids],0,15),record=True)
    x=x[:,-1];n=n[:,-1]
    c=I(out['controls']);c=c[mask[15,c]]
    v=W(w,15,'ff_out').T
    U=w['ff_out.weight']*w['ln_f.weight']
    z={}
    for name,u,s in out['units']:
        if not mask[15,u]:continue
        mat=U[I(out['classes'][name])]-U.mean(0)
        directions=t.cat([v[u:u+1],F.normalize(v[c])*v[u].norm()])
        a=F.linear(oracle.rms(x)[:,None]-oracle.rms(x[:,None]-n[:,u,None,None]*directions),mat)
        avg=a.mean(-1)
        z[name+str(u)]=dict(damage=ci(avg[:,0],3),excess=ci(s*(avg[:,0]-avg[:,1:].mean(1)),3),members=(s*a[:,0].mean(0)>0).float().mean(),active=ci(n[:,u]))
    dose=x.norm(dim=-1).mean()*.1
    base=F.linear(oracle.rms(x),U)
    ent=lambda p:-(p.log_softmax(-1)*p.softmax(-1)).sum(-1)
    clean=ent(base);top=base.topk(10,dim=-1).indices
    def calc(dirs):
        y=x[:,None,:]+dose*dirs
        free=F.linear(oracle.rms(y),U);locked=F.linear(y*t.rsqrt(x.square().mean(-1)[:,None,None]+1e-6),U)
        after=free.topk(10,dim=-1).indices
        total=ent(free)-clean[:,None];direct=ent(locked)-clean[:,None]
        keep=(top[:,None,:,None]==after[:,:,None,:]).any(-1).float().mean(-1)
        return t.stack([total,direct,total-direct,total*.5-direct,keep],2)
    for sign in [-1,1]:
        targets=I([445,881,1220]);targets=targets[mask[15,targets]]
        dirs=sign*F.normalize(v[t.cat([targets,c])])
        changes=t.cat([calc(chunk) for chunk in dirs.split(5)],1)
        for j,u in enumerate(targets.tolist()):
            z[f'e{sign}/{u}']=dict(effect=ci(changes[:,j],3),excess=ci(changes[:,j]-changes[:,len(targets):].mean(1),3),natural=ci(n[:,u],3))
    return z
def one(k,w):
    return dict(previous=contrast(w),lex=lexical(w),sink=sink(w),output=readouts(w))
if __name__=='__main__':run(one)
