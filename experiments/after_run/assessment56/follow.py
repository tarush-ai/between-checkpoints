from lib import *
import word,first,grammar,geometry
start=clock()
dates=M["model_dates"]
out={f:{} for f in ['refword','refine','refgram','refgeom']}
for k in reversed(dates):
    w=getw(k)
    if k==29052:
        grammar.fixed=grammar.center(grammar.capture(w)[1]);grammar.fin=grammar.direction(w)
    else:
        out['refine'][k]=packout(first.eval1(k,w))
        out['refword'][k]=packout(word.one(k,w))
        out['refgram'][k]=packout(grammar.measure(k,w))
    h=w['wte.weight'][geometry.X[:72]]
    rows=[]
    for i in range(16):
        h,n,z,*_=oracle.block(w,i,h,record=True)
        rows.append(geometry.reader(w,i,z,n)[0])
    if k!=29052:out['refgeom'][k]=packout(dict(slopes=t.stack(rows)))
    log("follow",k,round(clock()-start,2))
save(**{'follow.json':dict(wall=clock()-start,done=True)},**{label+'.json':dict(states=v) for label,v in out.items()})
