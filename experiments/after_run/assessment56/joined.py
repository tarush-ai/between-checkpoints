"""Calendar-sensitive tests on the same assays in A (original) and B (corrected)."""
from history import *
plan=src('amend');grid=src('grid')
def pieces(names):
    pool=merged(*names)
    def view(which):
        dates=grid['64']+({'base':[],'A':plan['comparison']['follow'],'B':plan['unique']}[which])
        return History({str(k):pool[str(k)] for k in dates})
    return view
first=pieces(['initial','extra','refine','brefine'])
word=pieces(['word','refword','brefword'])
gram=pieces(['gram','refgram','brefgram'])
geo=pieces(['geo','refgeom','brefgeom'])
def tests(which):
    h=first(which);v=h.V;d=h.k
    marks=first_checks(h)
    marks['truncated']=v('long_vs0')[:,1,1]>0
    marks['late_early']=v('long_vs0')[:,0,1]>0
    w=word(which);assert t.equal(w.k,d)
    v=w.V
    for i,u in enumerate(('U408','U390')):
        marks[u]=(v('previous','paired')[:,i,1]>0)&(v('previous','natural')[:,i,1]>0)
        marks[u+'paired']=v('previous','paired')[:,i,1]>0
        marks[u+'reverse']=v('previous','paired')[:,i,2]<0
    marks['both']=marks['U408']&marks['U390']
    for key in src('word')['states']['29052']['lex']:
        if key.startswith(' ') and key.islower():marks[key]=(v('lex',key,1)>115)&(v('lex',key,0)[:,1]>0)
    for key in ('years143','digits143'):
        marks[key]=(v('output',key,'damage')[:,2]<0)&(v('output',key,'excess')[:,1]>0)&(v('output',key,'members')>=.8)
    for key in src('word')['states']['29052']['output']:
        if key.startswith('e'):
            a=v('output',key,'effect');b=v('output',key,'excess')
            marks[key]=(a[:,0,1]>0)&(a[:,3,1]>0)&(b[:,2,1]>0)&(b[:,4,1]>0)&(a[:,4,0]>=.9)
    for key in src('word')['states']['29052']['sink']:
        a=v('sink',key,'raw');b=v('sink',key,'excess')
        marks['sink'+key]=(a[:,0,1]>0)&(a[:,1,2]<0)&(b[:,0,1]>0)&(b[:,1,2]<0)
    a=geo(which);assert t.equal(a.k,d)
    for j,name in enumerate(('fixed','local','energy','energyLocal')):
        r=a.V('slopes')[:,:,j,0].bool()
        marks[name]=r.all(1);marks['B14'+name]=r[:,14]
    g=gram(which);assert t.equal(g.k,d)
    v=g.V
    ok=(v('accuracy')[:,0]>=.8)&(v('margin')[:,:,1]>0).all(1)
    marks['syntax']=ok
    marks['three']=ok&(v('bounds')[:,2,2]<0)&(v('bounds')[:,17,1]>0)
    marks['two']=ok&(v('bounds')[:,1,2]<0)&(v('bounds')[:,16,1]>0)
    marks['transfer']=(v('gap')[:,:,:,1]>0).all((1,2))&(v('swaps')[:,1,:,:,2]<0).all((1,2))
    order=v('order')[:,:3]
    marks['B14H10']=ok&(v('cost')[:,2,1]>0)
    marks['same_leader']=ok&(order[:,0]==order[-1,0])
    marks['same_three']=ok&(order.sort(1).values==order[-1].sort().values).all(1)
    for j,name in enumerate(['refit','native','frozen','shuffle','final']):
        z=v('readers',name)[:,-1]
        marks[name]=(z[:,0]>=.8)&(z[:,1]>.5)
        marks[name+'center']=(v('readers',name+'_center')[:,-1,0]>=.8)
    acc=v('accuracy_rows')
    eq=ci((acc-acc[-1]).T,2)
    marks['equiv']=ok&(eq[:,1]>-.05)&(eq[:,2]<.05)
    costs=v('carriers')
    bounds=ci((costs-costs[-1]).transpose(0,1),5.4)
    marks['reciprocal']=marks['equiv']&(bounds[:,:,1]>0).any(1)&(bounds[:,:,2]<0).any(1)
    result={}
    for key,y in marks.items():
        report=h.test(y)
        for tier in ('8','16','32','64'):report.pop(tier,None)
        if y[-1]:
            after=d[d>d[~y][-1]] if (~y).any() else d
            report.update(suffix=after[:1],suffix_n=len(after))
        else:report.update(suffix=[],suffix_n=0)
        result[key]=report
    if which!='base':
        bb=I(grid['64']);bins=t.searchsorted(bb,d)
        oi=t.searchsorted(d,bb)
        for label,dates in [('quiet',plan['quiet']),('comparison',plan['comparison']['random'] if which=='A' else plan['unconditional']),('focused',plan['comparison']['focused'] if which=='A' else plan['focused'])]:
            idx=t.searchsorted(d,I(dates))
            i=oi[bins[idx]-1];j=oi[bins[idx]]
            changed={key:d[idx[(y[idx]!=y[i])&(y[idx]!=y[j])]] for key,y in marks.items()}
            result[label]={key:a for key,a in changed.items() if len(a)}
    return result
summary={k:tests(k) for k in ('base','A','B')}
audit=src('audit')['states']
summary['audit']={key:T([row[key] for row in audit.values()]).max() for key in next(iter(audit.values()))}
save(**{'joined.json':packout(summary)})
