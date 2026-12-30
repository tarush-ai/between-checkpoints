"""New discriminators after unmasking. Operate on the authenticated CUDA packets only."""
def check_candidates(public,ref):
 rows=[]
 for c in public:
  a=T(c['amplitude']);r,e=T(c['lengths']).unbind(1)
  h=T(c['chord']);v=T(c['outer']);y=T(c['truth'])
  z=(r[0].square()+r[-1].square()-h.square())/2
  net2=(a[-1]-a[0])*(a[-1]*r[-1].square()-a[0]*r[0].square())+a[-1]*a[0]*h.square()
  direct=(a[-1]-a[0]).square()*z-a[0]*a[-1]*h.square()
  fail=(net2<v[4])|(net2>v[5])|(direct<v[0])|(direct>v[1])|(y<v[2])|(y>v[3])|(direct*y>=0)|(trail(direct.abs(),y.abs())<=.1*net2)
  rows.append(stack([z-T(c['endpoint']),direct-T(c['direct']),net2,direct,y,fail.double()]))
 q=stack(rows)
 err=t.cat([q[:,:2],q[:,2:4]-ref[:len(q),:2]],1)
 mismatch=(ref[:len(q),4]!=-1)|(ref[:len(q),2]>q[:,4])|(ref[:len(q),3]<q[:,4])
 publish('crosscheck',dict(values=q),dict(n=len(q),residual=err.abs().amax(0),failures=q[:,5].sum(),other=mismatch.sum(),first=q[0]))
def roles(days,amp,phase):
 # Are literal flips robust to signed-amplitude coordinates? Does scalar overshoot matter?
 name='shorter' if phase==40 else 'pledge'
 checked=loadpart('checked'+name);p=loadpart(name)
 w=p['w'];idx=(w[:,1]-w[:,0])==phase
 L=w[idx];v=checked['writer'][idx,:,:,:512]
 r=checked['reader'][idx];a=p['outer'][idx,:,:512]
 y=amp[t.searchsorted(days,(L[:,0,None]+20*ar(1+phase//20)).contiguous()),:,:512].double()
 base=y[:,0];end=y[:,-1]
 excursion=((y>lead(base,end)[:,None])|(y<trail(base,end)[:,None])).any(1)
 switch=(y.amax(1)>0)&(y.amin(1)<0)
 j,l,h,n,f,truth=v.unbind(-1)
 net=n>f.square();strong=net&(j.abs()>.1*n)&(truth.abs()>.1*n)
 reverse=strong&(j*truth<0);forced=a[...,6]*a[...,7]<0
 calls=(net&(j.abs()>.1*n)&((l>.1*n)|(h<-.1*n))&((j*l)<0))
 yes=reverse[:,0];both=yes&reverse[:,1]
 def counts(*criteria):return stack([q.sum((0,2)) for q in criteria])
 bins=stack([counts(g,g&strong[:,0],g&yes,g&forced) for g in [~excursion,excursion,~switch,switch,excursion&~switch]])
 R,J,lower,upper,actual=r[...,:5].unbind(-1)
 active=(R.abs()>.02)&(J.abs()>.02);support=active&(actual.abs()>.02)
 flip=support&(actual*J<0)
 pred=active&((lower>.02)|(upper<-.02))
 reader=stack([T(R.numel()),active.sum(),support.sum(),flip.sum(),pred.sum(),(pred&(lower*J<0)).sum()])
 vv=counts(net[:,0],strong[:,0],yes,calls[:,0],forced,reverse[:,1],both,forced&both)
 byblock=stack([z.reshape(len(y),2,16,32).sum((0,1,3)) for z in [strong[:,0],yes,forced]])
 report=dict(days=L[:,0],reader=reader,writer=vv,blocks=byblock,excursions=bins,
   scalarFraction=quant(((end-base).abs()/y.diff(dim=1).abs().sum(1).clamp_min(1e-20))[yes]) if yes.any() else None,
  )
 publish('scale'+str(phase),dict(units=yes,pinned=forced,signed=both,exit=excursion),report)
def calendar_summary(n):
 g=loadpart('grid'+str(n))
 z=g['values']
 D,a,b,A,B0,c,e,u,v,x,y=z.unbind(-1)
 pair=t.unique(nx_opts().sort(1).values,dim=0,return_inverse=True)[1]
 def count(a,b,A,B0,tol):
  start=a.abs()-b.abs();end=A.abs()-B0.abs()
  active=(D.abs()>tol)&(start.abs()>tol)
  ok=active&(end.abs()>tol)
  yes=ok&(start*end<0)
  return stack([t.ones_like(a),active,ok,yes,ok&~yes&((a-A).abs()>tol),((a*A<0)&(trail(a.abs(),A.abs())>tol)),((b*B0<0)&(trail(b.abs(),B0.abs())>tol))])
 q=count(a,b,A,B0,.02)
 ff=count(a,b,c,e,.02);gg=count(u,v,x,y,.02)
 key=t.unique(pair)
 per=t.stack([q[:,:,pair==k].mean(2).sum(1) for k in key])
 assert (D-A-B0).abs().amax()<1e-7
 publish('total'+str(n),dict(host=q.sum(1),pair=per),dict(sweep=stack([count(a,b,A,B0,tol).sum((1,2)) for tol in [.005,.01,.02,.05]]),pairs=len(key),equalPair=per.mean(0)/len(D),
   order=ff.sum((1,2)),gain=gg.sum((1,2)),same=stack([(q[3]*ff[3]).sum(),(q[3]*gg[3]).sum()]),
   err=stack([(D-a-b).abs().amax(),(D-A-B0).abs().amax()]),disp=quant((a-A).abs().flatten())))
def run_nx():
 rows,join=arch()
 check_candidates([x for group in req['tests'] for x in group],loadpart('verdict')['results'])
 for n in (40,80,240):
  roles(join('date'),join('amp'),n)
  calendar_summary(n)
 future()
def future():
 source=loadpart('predictive')
 P=loadpart('calendarForecast')
 assert t.equal(source['yhat'],P['yhat'])
 y=source['y'];f=source['yhat']
 pair=t.unique(nx_opts().sort(1).values,dim=0,return_inverse=True)[1]
 line=[]
 for group in [P['held'],~P['held']]:
  avg=(f-y[:,None]).abs().mean(-1)
  bypair=stack([avg[:,:,pair==i].mean(2) for i in t.unique(pair[group])]).permute(1,0,2)
  # Joint resampling of time blocks and whole token-pair groups. Exploratory.
  g=rng(8373)
  def re(m):return t.randint(m,(4096,m),device=dev,generator=g)
  time=re(len(bypair));fam=re(bypair.size(1))
  draws=bypair[time[:,:,None],fam[:,None,:]].mean((1,2))
  d=draws[:,4:5]-draws
  gt=y[:,group].abs().diff(dim=2).squeeze(-1)
  pred=f[:,:,group].abs().diff(dim=3).squeeze(-1)
  opp=(gt[:,None].abs()>.02)
  rate=stack([((gt[:,None]*pred<0)&(pred.abs()>.02)&opp).sum((0,2)),((pred.abs()<=.02)&opp).sum((0,2))])
  line.append(dict(groups=bypair.size(1),error=bypair.mean((0,1)),diff=quant(d),decision=rate,n=opp.sum(),byDate=bypair.mean(1)))
 publish('later',dict(days=source['dates']),dict(held=line[0],seen=line[1]))
