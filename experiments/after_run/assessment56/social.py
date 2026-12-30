from tokens import *
vocab={s:j for j,s in enumerate(src("vocab"))}
words=Path("in_names").read_text().split('"""')[1].split()
pool=list(dict.fromkeys(s for s in words if ' '+s in vocab))
p=t.randperm(len(pool),generator=t.Generator(device=gpu).manual_seed(322),device=gpu)[:184].view(-1,2)
N=[[pool[j] for j in r] for r in p.tolist()]
def make(rows):
    x,n=encode([s for s,u,v in rows])
    tar=I([[vocab[' '+u],vocab[' '+v]] for _,u,v in rows])
    return x,n,tar
ios=[]
for fmt in ['At lunch, {} and {} sat together. {} handed a note to','After {} and {} arrived, {} passed the ball to','In the hallway, {} and {} were talking. {} handed a book to','The two classmates, {} and {}, were outside. {} said hello to']:
    ios.append(make([(fmt.format(u,v,z),o,z) for pair in N[24:] for u,v in [pair,pair[::-1]] for z,o in [(u,v),(v,u)]]))
def heights(pairs,fmt):
    return encode([fmt.format(a,u,b,v) for a,b in pairs for u in ['short','tall'] for v in ['short','tall']])
fit=heights(N[:24],"At school, {} is {}. At school, {} is {}.")
test=[heights(N[24:36]+src('slots')[1],s) for s in ["My friend {} is {}. My friend {} is {}.","People think {} is {}. People think {} is {}."]]
boxes=[]
for rev in [False,True]:
    rows=[]
    for a,b in src('boxes')['pairs'][16:]:
        for u,v in [('book','pen'),('pen','book')]:
            for action in ('keep','swap'):
                first,second=(b,a) if rev else (a,b)
                for j,z in enumerate([a,b]):
                    text=f'Box {a} contains the {u}. Box {b} contains the {v}. Please {action} the contents of box {first} and box {second}. Question: What is in box {z}? Answer: The'
                    rows.append((text,*((v,u) if j^(action=='swap') else (u,v))))
    boxes.append(make(rows))
plural=make([("Describe everyone who arrived. "+s+". As expected,",u,v)
    for pair in src('people')['pairs'][16:] for a,b in [pair,pair[::-1]]
    for s,u,v in [(f'Mr {b} arrived by himself','he','they'),(f'Mr {a} and Mr {b} arrived','they','he'),(f'Mr {b} arrived. Mr {b} arrived','he','they'),(f'Mr {a} arrived. Mr {b} arrived','they','he')]])
def extract(w,X):
    x,n=X
    z=w['wte.weight'][x];h=[]
    for i in range(16):
        z=oracle.block(w,i,z)
        h.append(z[A(len(n)),n-1])
    return t.stack(h,1).view(-1,2,2,16,384)
def axes(x):return t.stack([unit(x.diff(dim=j).mean((0,1,2))) for j in (1,2)])
def assess(x,r,e):
    c=x[:12].mean((0,1,2));z=x[12:]
    s=T([[-1,-1],[-1,1],[1,-1],[1,1]]).view(1,2,2,2,1)
    def ok(a,v=r):return (((a-c).unsqueeze(3)*v).sum(-1)*s)>0
    g=ok(z)
    joint=lambda a:a.all(3).float().mean((1,2))
    out=[*g.float().mean((1,2)).unbind(1),joint(g),joint(g)-joint(ok(z,r.mean(0)))]
    for j in (0,1):
        d=e[j]
        delta=((z.flip(j+1)-z)*d).sum(-1,True)
        flip=(g&~ok(z+delta*d)).float().mean((1,2))
        ctrl=(g&~ok(z+delta*d.roll(99,-1))).float().mean((1,2))
        out.extend([flip[:,j],flip[:,1-j],flip[:,j]-flip[:,1-j],flip[:,j]-ctrl[:,j]])
    return ci(t.stack(out,2),3.2)
def margins(w,data):
    x,n,tgt=data
    out=logits(w,last(w,x,n))
    return -out.gather(1,tgt).diff(dim=1).flatten()
def one(k,w):
    global fixed
    train=extract(w,fit)
    r=axes(train[:12]);e=axes(train[12:])
    if k==29052:fixed=(r,e)
    slot=[]
    for X in test:
        h=extract(w,X)
        slot.append(t.stack([assess(h,r,e),assess(h,*fixed)]))
    return dict(slots=t.stack(slot),pair_n=len(src('slots')[1]),io=[ci(margins(w,d).view(-1,2,2).mean(1),3) for d in ios],io_n=len(N[24:]),
        boxes=[ci(margins(w,d).view(-1,2,2,2).mean(1),3) for d in boxes],box_n=len(src('boxes')['pairs'][16:]),
        plural=ci(margins(w,plural).view(-1,2,4).mean(1),3),plural_n=len(src('people')['pairs'][16:]))
run(one,dates=list(reversed(M['model_dates'])))
