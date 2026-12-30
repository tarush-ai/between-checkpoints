from common11 import *
import zlib,base64
def receipt(k):
    z=h.doc('receipt'+k)
    if 'summary' in z:
        b=zlib.decompress(base64.b64decode(z['summary']))
        assert h.sha(b)==z['sha']
        z=json.loads(b)
    return z
def timing():
    v=[]
    for k in range(4801,4821):
        m=obs(k)('M').bool().reshape(96,2048)
        assert not m[:,-1].any()
        m=m[:,:2047]
        assert (m.all(1)==m.any(1)).all()
        v.append(m.sum())
    a=t.stack(v).double()
    L,d,hd,f,V=16,384,12,1536,50304
    fl=a*(6*(4*L*d*d+3*L*d*f+d*V)+12*L*d*1024+33*(13*d+4)+L*(13*f+16*d+hd*(9*1024+1))+d+5*V+2)
    b=receipt('bare');u=receipt('inline')
    assert b['endpoint']==u['endpoint'] and b['anchors']==u['anchors']
    seconds=t.stack([t.stack([T(z['train']).sum(),T(z['train']).sum()+T(z['inline']).sum(),T(z['elapsed']),T(z['seconds'])]) for z in (b,u)])
    return dict(valid=a,flops=fl.sum(),seconds=seconds,tps=196608*20/seconds,valid_tps=a.sum()/seconds,mfu=fl.sum()/seconds/835.5e12,
         retained=seconds[0]/seconds[1],added_ms=50*(seconds[1]-seconds[0]),inline=1000*T(u['inline']).mean())
def interval(q):
    return t.quantile(q,T([.05/6,1-.05/6]),dim=0)
def sensitivity(rows,methods,parents):
    # [window, hook, method, task, family]. Draw one parent and family weight per cluster, reused throughout.
    clusters=T(parents,I)
    ix=clusters.unique()
    m=t.stack([T(r['reg']) for w in rows for r in w['traces']]).reshape(len(rows),2,len(methods),3,128).sum(1)/1e7
    n=t.stack([T(r['qualified']) for w in rows for r in w['traces']]).reshape(len(rows),2,3).sum(1)*2
    miss=t.stack([T(r['miss']) for w in rows for r in w['traces']]).reshape_as(m[:,None].expand(-1,2,-1,-1,-1)).sum(1)
    z=t.stack([m[:,methods.index(a)]-m[:,methods.index(b)] for a,b in [('nativePair','logits'),('frozenBoth','SAE')]]+[miss[:,methods.index('hybrid')]-miss[:,methods.index('logits')]],1)
    def draw(k,seed):
        u=t.randint(k,(8192,k),device=D,generator=gen(seed))
        return nn.functional.one_hot(u,k).sum(1).double()
    from torch import nn
    parent=draw(len(ix),26918)@(ix[:,None]==clusters).double()
    family=draw(128,26919)
    def summarize(p,f):
        denom=(p@n)*128
        positive=denom>0
        g=(p@z.flatten(1)).reshape(-1,3,3,128)
        v=(g*f[:,None,None]).sum(-1)
        v[:,:2]/=denom[:,None].clamp_min(1)
        return [dict(n=positive[:,j].sum(),bounds=interval(v[positive[:,j],:,j])) if positive[:,j].any() else None for j in range(3)]
    return dict(both=summarize(parent,family),families=summarize(t.ones_like(parent),family),parents=summarize(parent,t.ones_like(family)),
                point=summarize(t.ones_like(parent[:1]),t.ones_like(family[:1])))
def cost(w):
    # Per-method component costs. Isolate shared forward, pilot and oracle from repeated readout.
    z=w['order'];rows=w['rows'];t0=T([x['common'] for x in rows])
    st=T([x['oracle_s'] for x in rows])
    amounts=[]
    for j,r in enumerate(rows):
        q=r['timing']
        fields=q['time']
        def charge(k):
            i=j//2
            a=fields.get(k,0);s=0;extra=0
            if k=='lastEdit':return [0,0,float(t0[j,1]+st[j])]
            if k in ('writes','nativePair'):a+=fields['writeLens']
            if k in ('jacobian','jacobianFit','hybrid'):extra+=q['gradient'][0]
            if k in ('tuned','tunedFit','hybrid') or (k=='frozenTuned' and i==0):
                s+=q['affine'];extra+=float(t0[j,2])
            if k.startswith('J') or k.startswith('frozenJ') or k=='hybrid':
                day=5 if k=='Jstep5' else 20 if k=='Jstep20' else 99 if k.startswith('frozen') else 1
                if i%day==0:
                    s+=q['J'][int(k[-1]) if k[-1] in '0123' else 0]
                    extra+=float(t0[j,3])
            if k.startswith(('seed','warm','cold','SAE','frozenSAE','epoch')) or k in ('hybrid','frozenBoth'):
                day=5 if '5' in k else 20 if '20' in k else 99 if 'frozen' in k else 1
                if i%day==0:
                    s+=q['warm'][str(day)][1][-1] if i and k.startswith('warm') else q['fit'][0 if k.startswith('epoch') else -1]
                    if k!='hybrid':extra+=float(t0[j,2])
                tag='SAE' if k=='hybrid' else 'frozenSAE' if k=='frozenBoth' else k
                if not tag.endswith('Lens'):a+=fields[tag+'Lens']
            if k=='hybrid':
                a+=sum(fields[b] for b in ('attention','logits','writeLens','identity','tuned','J0'))
            if k.endswith('Fit') and k[:-3] in fields:a+=fields[k[:-3]]
            return [a,s,extra]
        amounts.append([charge(k) for k in z])
    mat=T(amounts)
    return dict(forward=t0[::2,0].sum(),spare=t0[::2,1].sum(),corpus=t0[::2,2:].sum(0),oracle=st.sum(),
        components=mat.sum(0),first=mat[:2].sum((0,2)),repeated=mat[2:].sum((0,2)),worst=mat.sum(2).max(0).values)
