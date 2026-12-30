from core import *
D=E/'batch4'
src=(D/'dev.py').read_text().split('def induction(m):')[1]
exec('def natural(m):'+src.split('def natural(m):')[1].split('if __name__')[0])
exec('def measure(m):'+(D/'repair_loss.py').read_text().split('def measure(m):')[1].split('if __name__')[0])
# Historical dev.py and repair_loss.py, retain per-list contrasts and add A winner.
exec(('def induction(m):'+src.split('def natural')[0]).replace('induction(m)','copy_test(m,extra)').replace('83, win','83, win,*extra').replace('out[j] = ci(', 'out[j] = (').replace('[64:], 0.05 / 3)','[64:])').replace('base=ci(base[64:]), heads=out','base=base[64:], heads=out,rank=dr[:64].mean(0)'))
assert D==E/'batch4'
def metrics(q):
 h={j:ci(x,.05/3) for j,x in q['heads'].items()}
 base=ci(q['base'])
 return dict(win=q['win'],rank=q['rank'].tolist(),base=base,heads=h,passed=sorted(j for j,v in h.items() if j in (101,83,q['win']) and min(base[1],v[0][1],v[1][1],v[3][1])>0))
def run(t,s,extra=[]):
 m=model(t,s)
 q=copy_test(m,extra)
 u=natural(m).mean(1)
 v=measure(m)
 return q,np.concatenate([u,v.flatten()])
def intervals(x):return [ci(x[:128])]+ci(x[128:].reshape(-1,3))
def summary(q,l,b):
 r=intervals(l);d=intervals(l-b)
 return dict(copy=metrics(q),raw=r,change=d,primary=min(r[0][1],d[0][1])>0,repair=min(x[1] for x in r[1:3]+d[1:3])>0)
# Calibration at the original positive before D.
for t in [1250,0,*grid]:
 a,l=run(t,'A')
 if t==1250:
  old=read(D/'state1250.json')['ind']
  assert a['win']==old['win']==86 and 86 in metrics(a)['passed']
  assert np.allclose(metrics(a)['heads'][86],old['heads']['86'],atol=.0001)
  assert np.max(abs(l[128:].reshape(-1,3)-np.load(D/'loss1250.npy')))<.003
  first=a,l
  continue
 d,k=run(t,'D',[a['win']])
 if t==0:
  assert summary(a,l,l)==summary(d,k,k) and np.array_equal(l,k)
  bl,bk=l,k
  assert summary(*first,bl)['repair']
  print('calibration passed')
 def record(t,a,l,d,k):
  z=dict(A=summary(a,l,bl),D=summary(d,k,bk),delta=intervals(k-l),fixed_delta={j:ci(d['heads'][j]-v,.05/3) for j,v in a['heads'].items()})
  put(f'context{t}',z)
  print(t,[(z[s]['copy']['passed'],z[s]['repair'],z[s]['change'][1]) for s in 'AD'])
 record(t,a,l,d,k)
 if not t:record(1250,*first,*run(1250,'D',[first[0]['win']]))
