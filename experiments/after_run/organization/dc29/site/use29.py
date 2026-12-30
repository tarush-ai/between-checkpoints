from bank29 import *
class Prefix:
    # Only unchanged K,V strictly BEFORE the edited evidence position may be shared.
    def __init__(self,w,x,p):
        self.w=w;self.x=x;self.p=p
        n=x.size(1)
        self.phase=ar(n).float()[:,None]*10000.**(-ar(16).float()/16)
        self.C=self.phase.cos();self.S=self.phase.sin()
        self.ctx=[];self.state=[];self.act=[]
        z,m=passnet(w,x,grad=False,explicit=True)
        self.clean=z[:,-1]
        for l in range(16):
            v,_,a,out=m[l]
            self.state.append((v[:,p:]+out[:,p:]).clone())
            self.act.append(a[:,p].clone())
            tag=f'blocks.{l}.'
            if l:
                q=norm((m[l-1][0]+m[l-1][3])[:,:p],w[tag+'attn_norm.weight'])
                u=nn.linear(q,w[tag+'att_proj.weight'][384:]).view(len(x),p,2,12,32).permute(2,0,3,1,4)
                self.ctx.append((self.rotate(u[0],0),u[1]))
            else:self.ctx.append(None)
        self.mask=ar(n)>ar(n)[p:,None]
    def rotate(self,v,start):
        c=self.C[start:start+v.size(-2)];s=self.S[start:start+v.size(-2)]
        a,b=v.chunk(2,-1)
        return t.cat([a*c-b*s,a*s+b*c],-1)
    def apply(self,l,delta):
        z=self.state[l].expand(len(delta),-1,-1,-1).clone()
        z[:,:,0]+=delta
        a,b,n,_=z.shape
        w=self.w
        for j in range(l+1,16):
            tag=f'blocks.{j}.'
            v=norm(z,w[tag+'attn_norm.weight'])
            q,k,u=nn.linear(v,w[tag+'att_proj.weight']).view(a,b,n,3,12,32).permute(3,0,1,4,2,5)
            q=self.rotate(q,self.p);k=self.rotate(k,self.p)
            old,value=self.ctx[j]
            scale=t.cat([q@old.mT,q@k.mT],-1)/(32**.5)
            prob=scale.masked_fill(self.mask,-t.inf).softmax(-1)
            h0=prob[...,:self.p]@value+prob[...,self.p:]@u
            z=z+nn.linear(h0.transpose(2,3).reshape_as(z),w[tag+'attn_out.weight'])
            z=full(w,j,z)
        return norm(z[:,:,-1],w["ln_f.weight"])
def changes(prefix,l,j,means,kind):
    # input order F * four assignments * two requests
    b=len(prefix.x);X=prefix.act[l][:,j].view(-1,4,2,len(j))
    weight=params(prefix.w,l)[0][:,j].T
    def donor(a):
        return (X[:,ar(4)^a]-X).reshape(b,len(j)).T[:,:,None]*weight[:,None]
    A,B=donor(1),donor(2)
    if kind=='early':return t.cat((A,B))
    if kind=='screen':
        same=(X.roll(1,0)-X).reshape(b,len(j)).T[:,:,None]*weight[:,None]
        return t.stack([A[0],B[0],A[1],B[2],A[1]+A[2],B[1]+B[2],same[0]])
    m=X.view(b,-1).T[:,:,None]*weight[:,None]
    d=means[:,None,None]*weight[:,None]-m
    def tri(u,v):return t.stack([u,v,u+v])
    def match(src,target):
        return nn.normalize(src,dim=-1)*target.norm(dim=-1,keepdim=True)
    return t.cat([tri(-m[1],-m[2]),tri(d[1],d[2]),tri(d[3],d[4]),tri(d[5],d[6]),
        tri(match(d[3],d[1]),match(d[4],d[2])),tri(match(d[5],d[1]),match(d[6],d[2])),
        tri(match(d[1],d[1]*0+.001),match(d[2],d[2]*0+.001))])
def trials(w,spec,split,kind='screen',layers0=None):
    layers0=range(16) if layers0 is None else layers0
    x,y,p,_=bank(split)
    x=x[:,:,:2].flatten(0,2);y=y[:,:,:2].flatten(0,2)
    if kind=='joint':
        c,_,pe,_=bank(0 if split==1 else 6)
        ctx=Prefix(w,c[:,:,0].flatten(0,1),pe)
    idx={l:T(spec[l]['early' if kind=='early' else 'ids'],I) for l in layers0}
    for l,j in idx.items():valid(l,j)
    logs={l:[] for l in layers0};acc0=[];guard=[];doses={l:[] for l in layers0}
    for block in ar(len(x)).split(128):
        H=Prefix(w,x[block],p)
        acc0.append(logp(w,H.clean,y[block]))
        for l,J in idx.items():
            mu=ctx.act[l][:,J].mean(0) if kind=='joint' else None
            d=changes(H,l,J,mu,kind)
            zs=[]
            for group in t.cat([d[:1]*0,d]).split(6):zs.append(H.apply(l,group))
            z=t.cat(zs)
            sc=scores(w,z,y[block])
            guard.append((sc[0,:,:2]-acc0[-1][:,:2]).abs().max())
            cost=sc[:1]-sc[1:]
            cost[:,:,2]=sc[1:,:,2]
            logs[l].append(cost.view(len(d),-1,4,2,4).mean(2))
            doses[l].append(d.norm(dim=-1).mean(1))
        del H
    gate=acc(t.cat(acc0).view(-1,4,2,3))
    rows=[]
    for l,J in idx.items():
        c=t.cat(logs[l],1)
        val=c.mean(1)
        damage=val[:,:,0]
        row=dict(l=l,j=J,n=c.size(1),s=split,gate=gate,dose=t.stack(doses[l]).mean(0))
        if kind=='early':
            v=t.stack([damage[:7,0],damage[7:,1]],1)
            order=v.amin(1)
            row.update(hit=(order[0]>.001)&(order[0]>order[1:].max()),rank=1+(order[1:]>=order[0]).sum(),effect=v)
        elif kind=='screen':
            # On-diagonal costs on A and B, off-diagonal spill and context control.
            select=(damage[0,0]>.001)&(damage[1,1]>.001)&(damage[0,1].abs()<=.0005)&(damage[1,0].abs()<=.0005)
            split0=(damage[2,0]>.001)&(damage[3,1]>.001)&(damage[2,1].abs()<=.0005)&(damage[3,0].abs()<=.0005)
            row.update(effects=val,shared=select,split=split0,spared=(damage[6].abs()<=.0005).all(),band=bracket(c[:4,:,:,0].permute(1,0,2))[:,:,:3])
        else:
            cells=c.reshape(-1,3,c.size(1),2,4)
            cross=cells[:,2]-cells[:,0]-cells[:,1]
            row.update(cost=damage,inter=cross.mean(1)[:,:,:2],tv=val[:,:,2],band=bracket(cross[1,:,:,0]))
        rows.append(row)
    return dict(rows=rows,noop=t.stack(guard).max(),acc=gate)
def run(item):
    f=receipt('freeze')
    rows=[]
    for k in item['models']:
        w=physical(k)
        for s in (1,2):
            kind=item['analysis'];a=trials(w,f['rows'],s,kind)
            rows.append(dict(k=k,s=s,**a))
            print(k,s,a['noop'].item(),flush=True)
    return dict(panels=rows,kind=kind)
