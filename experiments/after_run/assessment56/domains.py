from tokens import *
v={s:i for i,s in enumerate(src('vocab'))}
raw=[s for s in src('nouns') if ' '+s in v and ' '+s+'s' in v]
words=[raw[j] for j in t.randperm(len(raw),device=gpu,generator=t.Generator(device=gpu).manual_seed(66)).tolist()]
def panels(j):
    rows=[[],[],[]]
    group=words[j::3]
    for i,a in enumerate(group):
        b=group[(i+17)%len(group)]
        q=[f'def transform({a}):\n    return',f'def parse_{b}({a}):\n    return',f'def check_{b}({a}):\n    assert'][j]
        rows[0].append((q,a,b))
        verb=('is','are') if j!=2 else ('was','were')
        q=[f'The {a}'+(i%2)*'s'+' on display',f'At present the {a}'+(i%2)*'s',f'Last year the {a}'+(i%2)*'s'][j]
        rows[2].append((q,verb[i%2],verb[1-i%2]))
    for i in range(2+j*110,112+j*110):
        a=i if j==2 else i+3
        b=a+[-2,-1,1,2][i%4]
        if ' '+str(a) in v and ' '+str(b) in v:
            rows[1].append((f'{i} + 0 =' if j==2 else f'{i}, {i+1}, {i+2},',str(a),str(b)))
    return [(*encode([r[0] for r in cohort]),I([[v[' '+a],v[' '+b]] for s,a,b in cohort])) for cohort in rows]
pan=[panels(j) for j in range(3)]
def measure(k,w):
    def fit(data,rank=False,drop=None):
        ids,n,y=data
        x=w['wte.weight'][ids];values=[]
        valid=(A(ids.size(1))>0)&(A(ids.size(1))<n[:,None])
        for i in range(16):
            x,z,h,*_=oracle.block(w,i,x,record=True)
            if rank:
                a=z[valid]*(unit(x[valid]-h[valid])@W(w,i,'ff_out'))
                m=len(a);mu=a.mean(0);b=1+(a.var(0)*(m-1)+m/(m+1)*mu.square())*.5
                values.append((mu*m/(m+1)-1.65*(b/((1+m/2)*(m+1))).sqrt()).clamp_min(0))
            if drop is not None:
                z[:,:,drop[i]]=0
                x=h+F.linear(z,W(w,i,'ff_out'))
        if rank:return t.stack(values).masked_fill(~mask,-t.inf)
        q=logits(w,x[A(len(n)),n-1])
        return -q.gather(1,y).diff().flatten()
    scores=t.stack([fit(d,True) for d in pan[0]])
    choices=[]
    for j in range(2):
        a=scores[j].clone()
        for r in range(3):
            if r!=j:a.scatter_(1,scores[r].topk(154,1).indices,-t.inf)
        choices.append(a.topk(16,1).indices)
    choices.append(t.rand(mask.shape,device=gpu,generator=t.Generator(device=gpu).manual_seed(158)).masked_fill(~mask,-1).topk(16,1).indices)
    result=[]
    for group in pan[1:]:
        g=[fit(d) for d in group]
        b=[(q>0).float().mean() for q in g]
        # Common-support triples, matched on positive clean margin.
        use=[t.ones_like(q,dtype=t.bool) for q in g]
        matched=[]
        for _ in range(min(map(len,g))):
            ix=g[0].masked_fill(~use[0]|(g[0]<=.05),t.inf).argmin()
            if not use[0][ix] or g[0][ix]<=.05:break
            use[0][ix]=False
            dif=[(q-g[0][ix]).abs().masked_fill(~z|(q<=0),t.inf) for q,z in zip(g[1:],use[1:])]
            if max(q.min() for q in dif)>.45:continue
            y=[ix]+[q.argmin() for q in dif]
            matched.append(t.stack(y))
            for j,l in enumerate(y):use[j][l]=False
        out=dict(base=b,count=list(map(len,g)),n=len(matched))
        if len(matched)>=20:
            rows=t.stack(matched).T
            clean=t.stack([a[i] for i,a in zip(rows,g)])
            after=t.stack([t.stack([fit(d,drop=r)[i] for d,i in zip(group,rows)]) for r in choices])
            damage=(after<0).float()
            out.update(margin=clean.mean(1),loss=ci(damage.movedim(2,0),3),extra=ci((damage[:2]-damage[2]).movedim(2,0),3),
                       specificity=ci(t.stack([damage[0,0]-damage[0,1],damage[1,1]-damage[1,0]],1),3))
        result.append(out)
    return dict(tasks=result)
run(measure)
