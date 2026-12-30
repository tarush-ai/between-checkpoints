"""Independent causal full prefix and cached query. Run true attention and product edits."""
from action25 import *
def head(c,l,hid,scale):
    w=c.w;tag='blocks.%d.'%l
    pre=c.before[l]
    z=norm(pre,w[tag+'attn_norm.weight'])
    q,k,a=nn.linear(z,w[tag+'att_proj.weight']).reshape(len(pre),3,12,32).unbind(1)
    u,b=q.chunk(2,-1)
    qr=t.cat([u*c.c-b*c.r,u*c.r+b*c.c],-1)
    ctx,val=c.g[l]
    scores=(qr[:,:,None]*ctx).sum(-1)
    probs=t.cat([scores,(q*k).sum(-1,True)],-1).div(32**.5).softmax(-1)
    out=(probs[:,:,:-1,None]*val).sum(2)+probs[:,:,-1:]*a
    out[:,hid]*=scale
    v=pre+nn.linear(out.flatten(1),w[tag+'attn_out.weight'])
    writer,proj,g=params(w,l)
    x,y=nn.linear(norm(v,g),proj).chunk(2,-1)
    return c.suffix(l,v+nn.linear(x*nn.silu(y),writer))
def run(item):
    b=prior('panels');bank=prior('selection')
    records=[];errors={};labels=['head','winner','match','random','paired','historical']
    for j in tasks:
        tr=bank[j]['trios'];i,k=bank[j]['choices']
        targets=[9*1536,*tr[i].tolist(),int(tr[k,0]),historic[j]]
        for day in dates:
            w=weights(day)
            out=w['ff_out.weight']
            for part in ['CA','CB']:
                p=b[str(j)+part];ix=t.cat([ar(16),ar(16)+256])
                x=p['x'][ix];c=End(w,x)
                clean=nn.linear(c.clean,out).double()
                full,marks=passnet(w,x,grad=False,explicit=True)
                base=nn.linear(full[:,-1],out).double()
                y=p['target'][:16]
                raw=base[:16].log_softmax(-1)[ar(16),y]
                inj=[]
                for delta in [-.04,-.02,-.005,0.,.005,.02,.04]:
                    alt=base[:16].clone();alt[ar(16),y]+=delta
                    eff=alt.log_softmax(-1)[ar(16),y]-raw
                    inj.append((eff-delta+t.log1p(raw.exp()*t.expm1(T(delta)))).abs().max())
                assert t.stack(inj).max()<1e-7
                logs=[]
                for a,adr in enumerate(targets):
                    l,u=divmod(adr,1536)
                    for scale in ([0.,.5,1.] if a in (0,1) else [0.]):
                        def edit(layer,which,z):
                            if layer!=l or which!=('att' if not a else 'prod'):return z
                            z=z.clone()
                            if not a:z[:,u,-1]*=scale
                            else:z[:,-1,u]*=scale
                            return z
                        h0,q=passnet(w,x,edit,False,True)
                        if not a:
                            h1=head(c,l,u,scale)
                        else:
                            prod=c.prod[l].clone()
                            prod[:,u]*=scale
                            h1=c.change(l,prod)
                            assert t.equal(q[l][2][:,:-1],marks[l][2][:,:-1])
                            restore=prod.clone();restore[:,u]=0;restore[:,u]+=c.prod[l][:,u]
                            assert t.equal(c.prod[l],restore)
                        oracle=nn.linear(h0[:,-1],out).double()
                        live=nn.linear(h1,out).double()
                        err=(oracle-live).abs().max()
                        movement=(oracle-base).abs().max()
                        drift=((oracle-base)-(live-clean)).abs().max()
                        ident=(live-clean).abs().max() if scale==1 else T(0)
                        logs.append(t.stack([err,drift,ident,movement]))
                rows=t.stack(logs)
                error=t.stack([(base-clean).abs().max(),rows[:,:3].max(),t.stack(inj).max()])
                records.append(dict(task=j,step=day,panel=part,error=error,checks=rows,head_effect=rows[0,3],mlp_effect=rows[3,3]))
                errors[j]=t.maximum(errors.get(j,T(0)),error.max())
            del w
    return dict(records=records,err=errors,order=labels,threshold=.0005)
