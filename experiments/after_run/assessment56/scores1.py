"""Trajectory diagnostics. Keep local prerequisites separate from joint tests."""
from history import *
tracks={};stats_out={}
def use(name):
    global h,v
    h=History(merged(name));v=h.V
def tag(name,y):
    assert y.shape==h.k.shape and y.dtype==t.bool
    d=h.k
    yes=d[y];no=d[~y]
    suffix=yes[yes>no[-1]] if len(no) else yes
    tracks[name]=dict(n=len(y),passed=len(yes),first=yes[:1],last=yes[-1:],end=y[-1],init=y[0] if d[0]==0 else None,
        suffix=suffix[:1],repeat=d[:-1][y[:-1]&y[1:]][:1],dates=yes,calendar=d)
def finalize(name):
    header='diagnostic,visits,passing,init,first,repeat,last,suffix,end,passing_W,observed_W'
    lines=[header]
    for key,item in packout(tracks).items():
        lines.append(','.join([key]+[' '.join(map(str,item[x])) if isinstance(item[x],list) else str(item[x]) for x in ['n','passed','init','first','repeat','last','suffix','end','dates','calendar']]))
    save(**{name+'.json':packout(stats_out),name+'.csv':'\n'.join(lines)+'\n'})
def main():
    use('meaning')
    for site in h.rows['29052']:
        a=v(site,'score')
        for j,l in enumerate(['inputs','reader','removal']):
            tag('004.'+site+'.'+l,(a[:,j,0,1]>.5)&(a[:,j,1,1]>0)&(a[:,j,2,1]>0))
    use('sparse')
    c=v('curve')
    ok=(v('competence')[:,:,1]>0).all(1)&(v('gap')[:,1]>0)
    tag('005.clean',ok)
    for j,l in enumerate(['fixed','local']):
        cc=c[:,j]
        g=(cc[:,0,:,1]>=.9)&(cc[:,1,:,1]>=-.1)&(cc[:,1,:,2]<=.1)&(v('sizes')<=2352)
        tag('005.'+l,ok&g.any(1))
        stats_out[l]=cc[-1,:2,-2]
    use('knowledge')
    for f in ('0','1'):
        g=v('choices',f,'combined')
        ok=v('choices',f,'both')>=10
        tag('008.both'+f,ok)
        tag('008.damage'+f,ok&(g[:,1,1]>0)&(g[:,6,1]>0))
        tag('008.donor'+f,ok&(g[:,1,1]>0)&(g[:,6,1]>0)&(g[:,7:10,2]<0).all(1)&(g[:,10:,1]>0).all(1))
    tag('009.both40',(v('choices','anchor40')>0).all(1))
    stats_out['flips']={k:r['choices']['flips'] for k,r in h.rows.items() if 'flips' in r['choices']}
    g=v('facts','cost')
    tag('028.recall',v('facts','qualified')>=12)
    tag('028.excess',(v('facts','common')>=12)&(g[:,[0,3,4],1]>0).all(1))
    stats_out['029']=v('facts','both').max()
    use('axes')
    tag('012.average',(v('summary')[:,:,2,1]>0).all(1))
    use('syntax')
    for j,r in enumerate(['Ai2','Ref']):
        a=t.stack([v('channels',p,'difference')[:,j,1] for p in range(len(h.rows['29052']['channels']))],1)
        tag('013.'+r,(a>0).all(1))
    for j in h.rows['29052']['number'][0]:
        a=t.stack([v('number',p,j) for p in range(len(h.rows['29052']['number']))],1)
        tag('017.B'+j,(a[:,:,2]<0).all(1))
    use('social')
    tag('023.all',(v('io')[...,1]>0).all((1,2)))
    for j,l in enumerate(['refit','fixed']):
        a=v('slots')[:,:,j]
        tag('030.'+l,((a[:,:,:,:2,0]>=.8).all(3)&(a[:,:,:,3,1]>0)&(a[:,:,:,[6,7,10,11],1]>0).all(3)).all(1).any(1))
        stats_out['slot'+l]=a[-1,:,:,2,0].amin(0).max()
    tag('031.both',(v('boxes')[...,1]>0).flatten(1).all(1))
    for j,name in enumerate(['coordinated','separate']):
        tag('032.'+name,(v('plural')[:,2*j:2*j+2,1]>0).all(1))
    use('wrap')
    tag('036.clean',(v('native')[:,0,1]>0)&(v('native')[:,1,2]<0))
    tag('036.shift',(v('shift')[:,:,[0,3,4],1]>0).all((1,2)))
    gain=t.stack([v('decoding',i,'gain') for i in range(len(h.rows['29052']['decoding']))],1)
    tag('035.curve',(gain[...,1]>0).all(2).any(1))
    stats_out['gain']=gain[-1]
    use('compete')
    for j in ('0','1'):
        clean=t.stack([v(j+r,'pooled')[:,1] for r in ('1','2')],1).amin(1)>0
        tag('045.clean'+j,clean)
        for key in (['old'] if j=='0' else ['old','current']):
            a=t.stack([v(j+r,key)[:,1] for r in ('1','2')],1)
            tag('043.primary'+j+key,clean&(a[:,:,0,1]>0).all(1))
            tag('043.clamp'+j+key,clean&(a[:,:,[0,3,4,6],1]>0).all((1,2)))
            tag('044.release'+j+key,clean&(a[:,:,1,2]<0).all(1)&(a[:,:,[0,2,4],1]>0).all((1,2)))
    stats_out['overlap']={k:r['overlap'] for k,r in h.rows.items() if 'overlap' in r}
    use('conflict')
    for name in ['prior','context','context_loss','specific','conflict','memory_shift7','memory_shift12']:
        tag('053.'+name,v('us','measures',name)[:,1]>0)
    tag('056.rescue',t.stack([v('cap','measures',key+str(j))[:,1] for key in ('prior','supply','novel') for j in (7,12)],1).amax(1)>0)
    use('attention')
    tag('021.any',v('sink','n')>0)
    stats_out['sinks']=v('sink','n')[[0,-1]]
    a=v('pr').view(-1,2,2,2,8).mean(4)
    d=(a-a[:1])*T([1,-1])[None,:,None,None]
    tag('066.PR',(d>=1).flatten(1).all(1))
    tag('066.tv',(v('tv')[...,1]>=.005).flatten(1).all(1))
    stats_out['PR']=d[-1]
    for j,label in enumerate(['high','low']):
        z=v('path',j,'ratio')
        tag('069.'+label,v('tails')[:,j]>=216)
        tag('069.path'+label,(z[:,:,1,1]>=.1).all(1) if not j else (z[:,:,1,2]<=-.1).all(1))
    finalize('scores1')
if __name__=='__main__':main()
