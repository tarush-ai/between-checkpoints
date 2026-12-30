from history import *
tests={};out={}
grid=src('grid')
def register(h,marks):
    for name,y in marks.items():
        assert y.ndim==1,name
        tests[name]=h.test(y)
        if name in ('B9H0','both_context','U408','U390','B14fixed','B14local','syntax','year','readout','B14H10','diam'):
            out[name]=y
h=History(merged('initial','extra','refine'))
register(h,first_checks(h))
h=History(merged('word','refword'))
v=h.V
for i,u in enumerate(['U408','U390']):
    register(h,{u:(v('previous','paired')[:,i,1]>0)&(v('previous','natural')[:,i,1]>0),
                u+'0.05':(v('previous','paired')[:,i,1]>0)&(v('previous','natural_null')[:,i]<.05)&(v('previous','paired_null')[:,i]<.05),
                u+'paired':v('previous','paired')[:,i,1]>0})
for key in src('word')['states']['29052']['lex']:
    if key.startswith(" ") and key.islower():
        register(h,{key:(v('lex',key,1)>115)&(v('lex',key,0)[:,1]>0)})
for key in src('word')['states']['29052']['sink']:
    a=v('sink',key,'raw');b=v('sink',key,'excess')
    register(h,{'sink'+key:(a[:,0,1]>0)&(a[:,1,2]<0)&(b[:,0,1]>0)&(b[:,1,2]<0)})
for key in ['years143','digits143']:
    register(h,{key:(v('output',key,'damage')[:,2]<0)&(v('output',key,'excess')[:,1]>0)&(v('output',key,'members')>=.8)})
for key in src('word')['states']['29052']['output']:
    if key.startswith('e'):
        a=v('output',key,'effect');b=v('output',key,'excess')
        register(h,{key:(a[:,0,1]>0)&(a[:,3,1]>0)&(b[:,2,1]>0)&(b[:,4,1]>0)&(a[:,4,0]>=.9)})
h=History(merged('paths'))
v=h.V
for j in ('8','11'):register(h,{'route'+j:(v('route',j)[:,[0,2,5,6],1]>0).all(1)})
for i,name in enumerate(src('paths')['states']['29052']['position']['sites']):
    register(h,{'pos'+name:((v('position','diff')[:,:5,i,1]>0)&(v('position','rho')[:,:5,i]>.8)).all(1)})
h=History(merged('gram'))
v=h.V
competent=(v('accuracy')[:,0]>=.8)&(v('margin')[:,:,1]>0).all(1)
marks={'syntax':competent}
for j,l in enumerate(['Ai2','Reference']):
    a=v('swaps')[:,j]
    marks['transfer'+l]=(v('gap')[:,:,:,1]>0).all((1,2))&(a[:,:,:,2]<0).all((1,2))&(v('swaps')[:,j+4,:,:,1]>0).all((1,2))
for j,l in enumerate(['B12H7','B15H6','B14H10','B13H7']):marks[l]=competent&(v('cost')[:,j,1]>0)
for l in ('refit','frozen','final','native','shuffle'):
    a=v('readers',l)[:,-1]
    marks[l]=(a[:,0]>=.8)&(a[:,1]>.5)
marks['readout']=marks['refit']&marks['frozen']&~marks['shuffle']
marks['three']=competent&(v('bounds')[:,2,2]<0)&(v('bounds')[:,17,1]>0)
acc=v('accuracy_rows')
diff=ci((acc-acc[-1]).T,2.0)
marks['equiv']=competent&(diff[:,1]>-.05)&(diff[:,2]<.05)
register(h,marks)
h=History(merged('geo'))
v=h.V
s=v('slopes')[:,:,:,0].bool()
for j,name in enumerate(['fixed','local','energy','energyLocal']):
    for i in range(16):register(h,{f'B{i}'+name:s[:,i,j]})
    register(h,{name:s[:,:,j].all(1)})
diam=v('diam')<=.01
span=(h.k<=29052-3750)&(A(len(h.k))<=len(h.k)-4)
perf=diam&(v('movement')>.05)&(v('js')[:,1,None]>.001)&span[:,None]
counts=perf.any(0)
d=h.k
if len(d)==64 and not Path('in_refine').exists():
    ok=T(M['calendar']).bool()
    saved=A(len(ok))
    choose=ok&(saved%20==0)&~t.isin(saved,d)
    legal=saved[choose]
    z=t.stack(list(out.values())+[diam.all(1)]).int()
    moves=z.diff(dim=1).abs()
    # exact 20-step saves between W400 and W500, then starts/drops and quiet comparisons
    near=legal[(legal>400)&(legal<500)]
    bins=t.searchsorted(d,legal)-1
    ranks=moves.sum(0).float()
    score=ranks[bins]
    candidates=(score>0)&~t.isin(legal,near)
    gen=t.Generator(device=gpu).manual_seed(261224)
    def pick(pop,n):
        vals=legal[pop]
        return vals[t.randperm(len(vals),generator=gen,device=gpu)[:n]]
    focused=t.cat([near,pick(candidates,16)])
    quiet=pick((score==0)&~t.isin(legal,focused),8)
    rand=pick(~t.isin(legal,t.cat([focused,quiet])),4)
    dates=t.cat([focused,quiet,rand]).sort().values
    extension=I([2500,7500,8740,8760,27500])
    extras=extension[ok[extension]&~t.isin(extension,d)]
    plan=dict(focused=focused,quiet=quiet,random=rand,n_candidates=candidates.sum(),n_quiet=(score==0).sum(),pool=len(legal),follow=dates,
              full=t.cat([dates,d]).sort().values,lang=t.cat([d,extras]).sort().values,extras=extras,anchors=t.cat([dates,d[-1:]]).sort().values,
              verify=t.cat([I([0,240,500,1000,14400,29052]),near]).sort().values)
else:plan={}
summary=dict(tests=tests,spectra=counts.sum(),spectral_dates=[d[y][:1] for y in perf.T],equivalence=diff,relative_spectral=diam.sum(1),plan=plan)
save(**{'roundone.json':packout(summary),'followup.json':packout(plan)})
