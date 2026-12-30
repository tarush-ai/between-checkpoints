from core import *
exec((D/'outputs.py').read_text().split('for step in [29052')[0])
def run(net,extra=None):
 global m,w,U
 m=net;w=m.layer(15,'ff_out').T
 U=m.w['ff_out.weight']*m.w['ln_f.weight']
 x,p=extract(panel()[32:160,:63])
 norm=w.norm(dim=1)
 var=torch.cat([F.linear(U,b).var(0) for b in w.split(128)])
 high=norm>=norm.quantile(.9)
 ordinary=torch.where(~high&(var>var.quantile(.1)))[0]
 controls=ordinary[torch.randperm(len(ordinary),generator=torch.Generator().manual_seed(759))[:20]].tolist()
 dose=float(x.norm(dim=1).median()*.10)
 scan=[]
 for u in torch.where(high)[0].tolist():
  sign=int(torch.sign(x.mean(0)@w[u]))
  z=enttest(x,u,dose*sign).mean(0)
  scan.append([u,sign,*z.tolist(),float(norm[u]),float(var[u])])
 chosen=[q[:2] for q in sorted([r for r in scan if r[2]>0 and r[5]>0],key=lambda r:r[6],reverse=True)[:3]]
 units=[]
 for name,idx in classes.items():
  score=(p*(w@(U[idx].mean(0)-U.mean(0)))*rms(x)).mean(0)
  for s in [1,-1]:units.append((name,int((s*score).argmax()),s))
 for u,s in [(203,1),(1013,-1)]:
  if ('years',u,s) not in units:units.append(('years',u,s))
 lock=dict(dose=dose,controls=controls,units=units,chosen=chosen)
 x,p=extract(fresh()[512:768,:63]);y,_=extract(fresh()[768:1024,:63])
 def evaluate(lock):
  units=lock['units'];ctrl=lock['controls'];dose=lock['dose']
  c={};e={}
  for name,u,s in units:
   mat=U[classes[name]]-U.mean(0)
   def diff(v):
    z=x-p[:,u,None]*v
    return F.linear(x*rms(x)-z*rms(z),mat)
   a=diff(w[u])*s
   b=torch.stack([diff(w[j]*norm[u]/norm[j]) for j in ctrl]).mean(0)*s
   r=ci(a.mean(1),.05/len(units));q=ci((a-b).mean(1),.05/len(units))
   members=float((a.mean(0)>0).float().mean())
   c[str((name,u,s))]=dict(effect=r,excess=q,members=members,passed=min(r[1],q[1])>0 and members>.5)
  for s in set(k[1] for k in lock['chosen']):
   b=torch.stack([enttest(y,j,dose*s) for j in ctrl]).mean(0)
   for u,sign in lock['chosen']:
    if sign!=s:continue
    a=enttest(y,u,dose*s)
    r=summary(a,3);q=summary(a-b,3)
    e[str((u,s))]=dict(actual=r,excess=q,passed=min(r['total'][1],r['half_minus_fixed'][1],q['mediated'][1],q['overlap'][1])>0 and r['overlap'][1]>.9)
  return dict(classes=c,entropy=e)
 return dict(lock=lock,scan=scan,local=evaluate(lock),fixed=evaluate(extra) if extra else None)
for t in grid:
 a=run(model(t,'A'))
 if t==29052:assert all(a['local']['entropy'][str((u,1))]['passed'] for u in [445,881]) and all(a['local']['classes'][str(k)]['passed'] for k in a['lock']['units'][:4])
 z={'A':a}
 if True:
  d=run(model(t,'D'),a['lock'])
  z['D']=d
  if not t:assert a['local']==d['local'] and a['lock']==d['lock']
 print(t,[[k for q in v['local'].values() for k,r in q.items() if r['passed']] for v in z.values()])
 put(f'output{t}',z)
