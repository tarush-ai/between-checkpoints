from lib import *
x,y,a,b=lists(892718,256)
long=arr('long').long()
regular=arr('regular')[:128].long()
def contexts(w):
    z=[]
    for ids in long.split(16):
        ix=A(29)+33
        h=forward(w,ids)
        early=logprob(w,h[:,ix-1],ids[:,ix])
        late=logprob(w,h[:,ix+449],ids[:,ix+450])
        cut=logprob(w,forward(w,ids[:,450:])[:,ix-1],ids[:,ix+450])
        z.append(t.stack([(late-early).mean(1),(late-cut).mean(1)],1))
    orig=[]
    for ids in regular.split(16):
        ix=t.cat([A(16)+41,A(16)+491])
        v=logprob(w,forward(w,ids)[:,ix-1],ids[:,ix]).reshape(-1,2,16)
        orig.append((v[:,1]-v[:,0]).mean(1))
    return t.cat(z),t.cat(orig)
def copy(w):
    ids=t.cat([x,y])
    vec=(w['ff_out.weight'][a]-w['ff_out.weight'][b]).repeat(2,1)
    x0=w['wte.weight'][ids];branch={};capture={}
    for i in range(16):
        h=x0
        x0,n,att,q,k,u,g=oracle.block(w,i,x0,record=True)
        if i not in (6,8,9):continue
        j={6:11,8:5,9:0}[i]
        out=heads(w,i,h)
        key=(q[:,:, -1]*k[:,:,13]).sum(-1)
        edge=((q[:,:,-1:]*k).sum(-1)/32**.5).softmax(-1)[:,:,13]
        effects=[]
        for idx in [j,(j+1)%12]:
            contribution=F.linear(out[:,idx],W(w,i,'attn_out')[:,32*idx:32*(idx+1)])
            new=x0.clone()
            new[:,-1]=ffn(w,i,att[:,-1]-contribution)
            branch[i,idx]=margin(w,layers(w,new,i+1),vec)
            if idx==j:capture[i]=[edge[:,idx],(contribution*vec*w['ln_f.weight']).sum(-1)]
    base=margin(w,x0,vec)
    diff=lambda x:x[:256]-x[256:]
    z={'behavior':ci(diff(base),3),'intact':ci(base[:256],3),'broken':ci(base[256:],3)}
    for i,j in [(6,11),(8,5),(9,0)]:
        edge,dr=capture[i]
        damage=diff(base-branch[i,j])
        ctrl=diff(base-branch[i,(j+1)%12])
        z[f'B{i}H{j}']=ci(t.stack([diff(edge),diff(dr*t.rsqrt(x0[:,-1].square().mean(-1)+1e-6)),damage,damage-ctrl],1),3)
    return z
ref=None
def eval1(k,w):
    global ref
    val=contexts(w)
    if k==0:ref=val
    elif ref is None:ref=contexts(getw(0))
    z=copy(w)
    z.update(long=ci(val[0],3),long_vs0=ci(val[0]-ref[0],3),orig_vs0=ci(val[1]-ref[1],3))
    return z
if __name__=='__main__':run(eval1)

