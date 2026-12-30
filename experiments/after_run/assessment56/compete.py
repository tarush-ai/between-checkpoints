from tokens import *
from lastpos import Cache
vocab={v:j for j,v in enumerate(src("vocab"))}
words=Path("in_names").read_text().split('"""')[1].split()
names=list(dict.fromkeys(s for s in words if ' '+s in vocab))
nouns=[u for u in src('nouns') if u not in ('river','fence','rock','boat')]
g=t.Generator(device=gpu).manual_seed(528)
nouns=[nouns[j] for j in t.randperm(len(nouns),generator=g,device=gpu).tolist()]
names=[names[j] for j in t.randperm(len(names),generator=g,device=gpu).tolist()]
frames=[('In the hallway, {} and {} were talking. {} handed a book to','The {} beside the {}','river'),
        ('In the courtyard, {} and {} were talking. {} handed a letter to','The {} next to the {}','fence'),
        ('Inside the library, {} and {} were studying. {} handed a pen to','The {} beside the {}','boat')]
def prepare(q,r):
    start,z=[(0,20),(20,56),(56,92)][r]
    rows=[]
    for j in range(start,z):
        a,b=names[2*j:2*j+2]
        if q==0:
            for u,v in [(a,b),(b,a)]:
                for src,dst in [(u,v),(v,u)]:
                    rows.append((frames[r][0].format(u,v,src),dst,src))
        else:
            for d0 in ['','s']:
                for s in ['','s']:
                    rows.append((frames[r][1].format(nouns[j]+s,frames[r][2]+d0),*(('are','is') if s else ('is','are'))))
    return *encode([s for s,u,v in rows]),I([[vocab[' '+u],vocab[' '+v]] for s,u,v in rows])
design=[[prepare(q,r) for r in range(3)] for q in range(2)]
def study(w,P):
    x,n,y=P
    L=Cache(w,x,n)
    dir=(w['ff_out.weight'][y[:,0]]-w['ff_out.weight'][y[:,1]])*w['ln_f.weight']
    base={};orig=L.live(save=base)[0]
    err=agree(orig,L.h,.002)
    scale=t.rsqrt(orig.square().mean(-1,True)+1e-6)
    margin=lambda x:(oracle.rms(x)*dir).sum(-1)
    clean=margin(orig)
    def screen():
        a=[]
        for layer in range(16):
            def hook(i,z):
                if layer==i:z[A(12),:,A(12)]=0
                return z
            p=L.live(layer,head=hook,width=12)
            a.append((clean-margin(p)).view(12,-1,4).mean(2))
        return t.cat(a)
    def lesion(keys):
        def head(i,z):
            z[:,:,keys[i]]=0
            return z
        return (clean-margin(L.live(head=head)[0])).view(-1,4).mean(1)
    def dose(sites,layer):
        # Arm = clean, primary, candidate, both, primary + clamp. Doses change sign and size.
        K=5
        def head(i,z):
            for site in sites:
                if i!=site//12:continue
                j=site%12
                c=base[i][0][0,:,j]
                sham=c.roll(9,1)
                op=W(w,i,'attn_out')[:,32*j:32*j+32]
                sham=sham*(F.linear(c,op).norm(dim=1)/F.linear(sham,op).norm(dim=1).clamp_min(1e-10))[:,None]
                arm=t.stack([c*.5,c*0,c*1.5,c+sham,c])
                z.view(K,5,len(n),12,32)[:,[1,3,4],:,j]=arm[:,None]
            return z
        capture={}
        def mlp(i,z):
            if i==layer:
                h=z.view(K,5,len(n),1536)
                h[:,[2,3]]=0;h[:,4]=base[i][1][0]
            return z
        x=L.live(min(layer,min(sites)//12),head,mlp,width=K*5,save=capture)
        y=x.view(K,5,len(n),384)
        c,a,b,ab,clamp=margin(y).unbind(1)
        fixed=((y[:,1]-y[:,4])*dir*scale).sum(-1)
        direct=(F.linear(capture[layer][1].view(K,5,len(n),1536)[:,:2],W(w,layer,'ff_out'))*dir*scale).sum(-1)
        values=t.stack([c-a,direct[:,0],direct[:,1]-direct[:,0],a-ab-(c-b),a-clamp,a-ab,fixed],2)
        return ci(values.view(K,-1,4,7).mean(2).transpose(0,1),3.5)
    return clean.view(-1,2,2),screen,dose,lesion,err
def one(k,w):
    tasks=[];g=t.Generator(device=gpu).manual_seed(7318)
    for q in range(2):
        tasks.append([study(w,P) for P in design[q]])
    result={}
    for j,arr in enumerate(tasks):
        for r,(values,_,dose,_,err) in enumerate(arr):
            out=dict(cell=ci(values.mean(1),2.7),pooled=ci(values.mean((1,2)),2.7),err=err)
            if r:
                out.update(old=dose([153] if not j else [151,186],12))
                if j:out.update(current=dose([178],14))
            result[str(j)+str(r)]=out
    # Pair discovery item clusters within 0.4 logit before any head ranking.
    means=[task[0][0].abs().mean((1,2)) for task in tasks]
    dist=(means[0][:,None]-means[1]).abs()
    pair=[]
    for _ in range(20):
        ii=dist.argmin();a=ii//20;b=ii%20
        if dist[a,b]>=.4:break
        pair.append(t.stack([a,b]));dist[a]=t.inf;dist[:,b]=t.inf
    result['matched']=len(pair)
    if len(pair)>=5 and all((result[str(q)+str(r)]['pooled'][1]>0) for q in range(2) for r in (1,2)):
        groups=[]
        for q in range(2):
            s=tasks[q][0][1]()[:,t.stack(pair)[:,q]].mean(1)
            groups.append((s.argsort(descending=True).argsort()<24).view(16,12))
        a,b=groups
        overlap=(a&b).sum()
        perm=t.rand(10000,16,12,device=gpu,generator=g).argsort(2)
        null=(a&b[None].expand(len(perm),-1,-1).gather(2,perm)).sum((1,2))
        result.update(overlap=overlap,chance=null.float().mean(),p=((null>=overlap).sum()+1)/10001)
        for q in range(2):
            for r in (1,2):
                fn=tasks[q][r][3]
                result[str(q)+str(r)]['costs']=ci(t.stack([fn(p) for p in (a,b,a&b,a&~b,b&~a)],1),3)
    return result
run(one)
