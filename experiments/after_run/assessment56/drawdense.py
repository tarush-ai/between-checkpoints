from lib import *
g=t.Generator(device=gpu).manual_seed(86261)
ok=T(M['calendar']).bool()
base=240*(A(120)+1)
base=base[(base+120<=29052)&(base!=5000)]
base=base[ok[base[:,None]+A(121)].all(1)]
def pick(x):return x[t.randint(len(x),(1,),generator=g,device=gpu)[0]]
samples=[];report={}
used=t.zeros_like(ok)
for j in [4,0]:
    data=t.frombuffer(bytearray(checked('tile-runs'+str(j))[0]),dtype=t.int32).cuda().view(-1,6).long()
    u,a,b,s,omit,censor=data.T
    assert mask.flatten()[u].all()
    assert ((b-a>=2).sum()==(140892 if j==4 else 161057))
    # Indexed by neuron and update. Exactly one entry per qualifying date.
    occ=t.zeros((24576,29054),dtype=t.int8,device=gpu)
    occ[u,a]=1
    # Preserve consecutive polarity reversals.
    occ.index_put_((u,b+1),-t.ones_like(u,dtype=t.int8),accumulate=True)
    occ=occ.cumsum(1,dtype=t.int8)
    assert occ.min()>=0 and occ.max()<=1
    first=(a-1)//20*20
    parent=first//240*240
    use=(a>first)&(a<=first+19)&(first+20<=parent+120)&(censor==0)&(b-a>=2)&t.isin(parent,base)
    dated=(a+19)//20*20
    for missed in [True,False]:
        keep=use&((b<first+20) if missed else (dated+40<=b))&~used[parent]
        ix=keep.nonzero().flatten()
        quiet=parent[ix,None]+20*A(6)
        legal=(quiet-first[ix,None]).abs()>20
        legal&=~occ[u[ix,None,None],quiet[:,:,None]+A(21)].bool().any(-1)
        possible=ix[legal.any(1)]
        parents=parent[possible].unique()
        report[f'{j}-{missed}']=[len(parents),len(possible)]
        if not len(parents):continue
        p=pick(parents);used[p]=True
        pool=possible[parent[possible]==p]
        i=pick(pool);idx=(ix==i).nonzero().item()
        opts=quiet[idx,legal[idx]]
        q=pick(opts)
        samples.append(dict(parent=p,unit=u[i],family=j,missed=missed,polarity=s[i],begin=a[i],last=b[i],event=first[i],quiet=q,eligible=[len(parents),len(pool),len(opts)]))
save(**{'drawdense.json':packout(dict(cases=samples,support=report,parents=[r['parent'] for r in samples],roots=[5000]+[r['parent'] for r in samples]))})
