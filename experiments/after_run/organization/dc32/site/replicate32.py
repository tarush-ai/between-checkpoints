"""Two independently nominated copy readers on a shared-initialization pair."""
from lab32 import *
from math import prod
pins={z['W']:z for z in map(json.loads,(SITE/'pins.csv').read_text().splitlines())}
pairs=[(2480,2500),(6220,6250),(12460,12500),(21240,21250),(29052,29052)]
retrospective={9:105,11:1399,13:576}
def asset(r,k):
    pin=r[k];f,check=h.inputs[pin]
    assert check==pin
    n=os.fstat(f).st_size
    data=os.pread(f,n,0)
    if k=='sha':assert n==r['size'] and h.sha(data)==pin
    else:assert hashlib.sha1(('blob %d'%n).encode()+b'\0'+data).hexdigest()==pin
    return data
def public(k):
    r=pins[k]
    data=asset(r,'sha')
    sz=int.from_bytes(data[:8],'little')
    assert 0<sz<1_000_000
    header=json.loads(data[8:8+sz])
    body=t.frombuffer(bytearray(data[8+sz:]),dtype=t.float32).cuda()
    w={};ranges=[]
    for name,q in header.items():
        if name=='__metadata__':continue
        lo,hi=q['data_offsets'];ranges.append((lo,hi))
        assert lo%4==0 and hi-lo==prod(q['shape'])*4 and q['dtype']=='F32' and name.startswith('model.transformer.')
        w[name.split('model.transformer.')[1]]=body[lo//4:hi//4].view(q['shape'])
    ranges.sort()
    assert len(w)==99 and w['ff_out.weight'].shape==(50304,384) and body.isfinite().all()
    assert ranges[0][0]==0 and ranges[-1][1]==body.numel()*4 and all(l[1]==r[0] for l,r in zip(ranges,ranges[1:]))
    return w
def validate():
    for k,r in pins.items():
        cfg=json.loads(asset(r,'config'));tok=json.loads(asset(r,'tokenizer'))
        assert r['tokenizer']==pins[29052]['tokenizer']
        assert cfg.get('hidden_size',cfg.get('d_model'))==384 and cfg.get('num_attention_heads',cfg.get('n_heads'))==12
        assert cfg.get('num_hidden_layers',cfg.get('n_layers'))==16 and cfg.get('activation_type','swiglu').lower()=='swiglu'
        assert cfg.get('rope_theta',10000)==10000 and cfg.get('layer_norm_eps',1e-6)==1e-6
        assert tok['model']['type']=='BPE' and set(tok['model']['vocab'].values())|{r['id'] for r in tok['added_tokens']}==set(range(50280))
def menu(a,b):
    # Disjoint random draws across construction and the two held sets. Both histories receive exactly the same rows.
    x,y,_=menus(0,a,128,321700+100*b)
    return x,y
def nominate(w,a):
    x,y=menu(a,0)
    with t.enable_grad():
        last,m=passnet(w,x,grad=True)
        loss=nn.cross_entropy(nn.linear(last[:,-1],w['ff_out.weight']),y[:,0],reduction='sum')
        act=[m[l][2] for l in range(16)]
        g=t.autograd.grad(loss,act)
    chosen=[]
    for l in range(16):
        ids=allowed(l)
        if l in retrospective:ids=ids[ids!=retrospective[l]]
        u=act[l].detach()[:,-1,ids].double()
        d=-(g[l][:,-1,ids].double()*u).mean(0)
        chosen.append(t.stack([ids[d.argmax()],ids[u.abs().mean(0).argmax()],ids[at(len(ids),322700+l+100*a)[0]]]))
    return t.stack(chosen)
def assess(w,x,y,roster):
    e=End(w,x)
    log=dist(w,e.clean);orig=log.gather(1,y)
    skill=(orig[:,0]>orig[:,1]).view(-1,2).double().mean(0)
    rows=[];noise=[]
    for l,ids in enumerate(roster):
        valid(l,ids)
        vec=e.remove(l,ids)
        ref=e.change(l,e.prod[l])
        z=t.cat([ref[None],vec])
        raw=scores(w,z,y)
        noise.append((orig[:,0]-raw[0,:,0]).abs().max())
        cost=raw[0,None,:,0]-raw[1:,:,0]
        margin=raw[0,None,:,1]-raw[1:,:,1]
        effect=cost.view(len(ids),128,2)
        pair=effect.mean(2)
        diff=pair-pair[-1]
        rows.append(t.stack([pair.mean(1),margin.mean(1),raw[1:,:,2].mean(1),pair.std(1)/128**.5,
            diff.mean(1),diff.std(1)/128**.5,*effect.mean(1).unbind(-1)],-1))
    return t.stack(rows),skill,t.stack(noise).max()
def qualify(stats,skill):
    # [model,task,split,layer,method,field]
    ok=(skill.amin((2,3))>=.75)
    raw=stats[...,0]>.001
    matched=stats[...,4]>.001
    direction=stats[...,6:].amin(-1)>0
    use=(raw&matched&direction).all(2)&ok[:,:,None,None]
    safe=((stats[...,0]-6*stats[...,3]>.001)&(stats[...,4]-6*stats[...,5]>.001)).all(2)&use
    return use,safe,ok
def summary(used,skill,roster):
    active=used[0,:,:,0]
    eligible=active&skill[1,:,None]
    same=used[1,:,:,0]&eligible
    refit=used[1,:,:,1]&eligible
    rival=used[1,:,:,3]&eligible
    equal=(roster[:,:,0]==roster[:,:,1])
    return dict(raw=used.sum(2),skill=skill,active=active.sum(1),eligible=eligible.sum(1),
        frozen=same.sum(1),alternative=refit.sum(1),activation=rival.sum(1),
        identical=equal.sum(1),both=(refit&same).sum(1),refit_only=(refit&~same).sum(1),frozen_only=(same&~refit).sum(1),
        empty=(eligible&~same&~refit).sum(1),joint=T([int(eligible.sum()),int(same.sum()),int(refit.sum()),int(rival.sum())],I),
        location=(refit&~equal).sum(1),shortfall=(eligible.sum(1)>same.sum(1)))
def challenge(w):
    for l,u in retrospective.items():
        valid(l,T([u],I))
    return fixed_deletions(w)

def fixed_deletions(w):
    """The three published addresses, with no search or access to the discovery roster."""
    rows=[]
    for b in (0,1):
        bank=copybank(328500+b,256)
        x=bank['x'];y=t.stack([bank['target'],bank['foil']],1).repeat(2,1)
        e=End(w,x)
        out=[]
        for l,u in retrospective.items():
            z=t.stack([e.change(l,e.prod[l]),e.remove(l,T([u],I))[0]])
            v=scores(w,z,y)
            d=v[0,:,:2]-v[1,:,:2]
            interaction=d[:256]-d[256:]
            out.append(t.stack([d[:256].mean(0),d[256:].mean(0),interaction.mean(0),interaction.std(0)/16]))
        rows.append(t.stack(out))
    return t.stack(rows)
def run(item):
    guard=basic();validate()
    assert len(pins)==6
    m=t.cat([menu(a,b)[0] for a in range(2) for b in range(3)])
    assert len(m.unique(dim=0))==len(m)
    both=[physical(29052),public(29052)]
    assert set(both[0])==set(both[1]) and all(both[0][n].shape==both[1][n].shape for n in both[0])
    rows=[]
    for a in range(2):
        u,v=[nominate(w,a) for w in both]
        assert t.equal(u[:,2],v[:,2])
        rows.append(t.stack([u[:,0],v[:,0],u[:,1],v[:,1],u[:,2]],1))
    roster=t.stack(rows)
    print('FROZEN',h.digest(roster.tolist()),flush=True)
    baseline=public(0)
    def cold(a,b):
        x,y=menu(a,b);z=End(baseline,x).clean
        return accuracy(dist(baseline,z).gather(1,y))
    coldstart=t.stack([t.stack([cold(a,b) for b in [1,2]]) for a in [0,1]])
    archive=[];worst=[];earlier=[]
    for i,(r,p) in enumerate(pairs):
        nets=both if i==4 else [physical(r),public(p)]
        result=[assess(w,*menu(a,b),roster[a]) for w in nets for a in range(2) for b in (1,2)]
        values,skill,noise=map(t.stack,zip(*result))
        values=values.view(2,2,2,16,5,8);skill=skill.view(2,2,2,2)
        used,strict,ready=qualify(values,skill)
        archive.append(dict(reference=r,public=p,accuracy=skill,active=used,diagnostic=strict,
            screen=summary(used,ready,roster),guarded=summary(strict,ready,roster)))
        earlier.append((values[...,0]*1.e7).round().long())
        worst.append(noise.max())
        print('AGE',r,p,tick(),flush=True)
    import second32
    verify=second32.check(both,roster,menu,values,used)
    return dict(guard=guard,choice=roster,visits=archive,cold=coldstart,terminal=values,noop=t.stack(worst),
       doses_e7=t.stack(earlier),retrospective=t.stack([challenge(w) for w in both]),check=verify,
       methods='frozen_Reference frozen_Ai2 activity_Reference activity_Ai2 random',fields='loss margin tv se net net_se first second')
