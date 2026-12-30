import numpy as np,json,csv,sys
from scipy.stats import t as student
from pathlib import Path
V=Path(__file__).resolve().parent
C=Path(sys.argv[1]).resolve(strict=True)
N=C/'data'
E=C/'dolma'
V=Path(sys.argv[2])
V.mkdir(parents=True,exist_ok=False)
L=C/'legacy'
def get(p,k):return json.loads((p/(k+'.json')).read_text())
def put(k,x):(V/(k+'.json')).write_text(json.dumps(x,indent=1,allow_nan=False,default=lambda a:a.item()))
def pos(v,inds):return all(v[j][1]>0 for j in inds)
def support(q):return q['zero'][1]>q['random'][2] and all(x[1]>0 for x in q['order']) and max(abs(x) for k in ['same','opposite','mean'] for x in q[k])<.1*q['clean'][0]
def ci(v):
 v=np.array(v);m=v.mean(0);d=student.ppf(.975,len(v)-1)*v.std(0,ddof=1)/len(v)**.5
 return np.stack([m,m-d,m+d],-1).tolist()
def factual(z):
 if z.shape[1]<12 or z[:,:,0].sum(0).min()==0:return dict(n=z.shape[1],passed=False)
 rows=[ci(r.mean(0)) for r in np.split(z,2)]+[ci((z*z[:,:,:1]).sum(0)/z[:,:,:1].sum(0))]
 return dict(n=z.shape[1],ci=rows,passed=all(pos(r,[1,4,5]) and r[3][2]<.1 for r in rows))
def factarray(p,t):
 return np.concatenate([get(p,k+str(t))['raw'] for k in ['specific','travel']])
def gate(i,p,t=29052,fixed=''):
 r=lambda k:get(p,fixed+k+str(t))
 if i==6:
  return all(v['hits'][0]>=10 and v['excess'][1]>0 and max(v['hits'][1:])==0 for v in [r('community'),r('natural')])
 if i==7:return gate(6,p,t) and max(a[2] for a in r('vote_repair')['loss'][1:3])<.2 and min(a[1] for a in r('vote_repair')['adv'])>0 and r('substitute')['excess'][1]>0 and r('substitute')['vs_random'][1]>0 and max(r('substitute')['single'])<.25
 if i==8:return all(support(r('subset')[j]) for j in '01')
 if i==9:
  v=r('subset')
  return v['ranked'][0]['disjoint']>0 and max(z['flips'] for z in v['random'])==0 and all(r('transfer')[j]['single_excess'][1]>0 and r('transfer')[j]['singleranked']['orders'][1]==0 for j in '01')
 if i==12:
  errors=get(p,'rotation') if (p/'rotation.json').exists() else r('axes')['max_logit_errors']
  return max(errors)<.003 and all(min(a[1] for a in r(k)['summary'][3:])>0 for k in ['wug','perceptual'])
 if i==13:return all(row['z'][0]>2 and row['z'][1]<1 and all(pos(row['ci'][j],[0,1]) for j in [0,5,6]) for row in r('final'))
 if i==24:return all(pos(q['ci'],[2,8,9,10,11,13]) and pos(r('shuffle')[j],[3,4]) and r('randomfv')[j]['gain'][1]>0 for j,q in enumerate(r('transfer')))
 if i==25:return gate(24,p,t) and pos(r('weighted')['sim'],range(12,22))
 if i==27:return all(r(k)['advantage'][1]>0 for k in ['sound','natural']) and all(pos(q[k],[0,3,4]) for q in r('sound')['by_spelling'] for k in ['hosts','words'])
 if i==28:return factual(factarray(p,t))['passed']
 if i==33:return get(p,'divMoreLock')['choice'][1]==3 and get(p,'divMore')[str(t)]['paired'][1]>0 and min(r('divConfirm')[k][1] for k in ['byDivisor','excess'])>0
def shared(p,q,t,second=False):
 items=[get(x,'specific_lock')['items'] for x in (p,q)]
 def eligible(x):
  l=get(x,'facts_lock')
  keep=set()
  for k,pairs in [('us',[r[:2] for r in l['chains']]),('world',l['geo'])]:
   for j,pair in enumerate(pairs):
    if all(v[j] for tt in ([29052,29042] if second else [t]) for v in get(x,'recall'+str(tt))[k][:2]):keep.add(tuple(pair))
  return keep
 matched=sorted(eligible(p)&eligible(q)&set(map(tuple,items[0]))&set(map(tuple,items[1])))
 ix=[[v.index(list(z)) for z in matched] for v in items]
 a,d=[factarray(x,t)[:,j,:] for x,j in zip((p,q),ix)]
 out=dict(items=matched,A=factual(a),D=factual(d))
 if len(matched)>1:out['delta']=ci((d-a).mean(0))
 if second:out['fixed']=factual(np.array(get(q,'fixed_facts'+str(t))['raw'])[:,ix[0],:])
 return out
groups={'choices':[8,9],'axes':[12],'sound':[27],'facts':[28],'grammar':[13],'division':[33],'url':[6],'vector':[24,25]}
exp=[]
for g,ids in groups.items():
 for t in [*range(0,28751,1250),29042,29052]:
  p,q=[C/'expand'/g/str(t)/s for s in 'AD']
  if not all(x.exists() for x in (p,q)):continue
  for i in ids:
   r=dict(id=f'M{i:03d}',step=t)
   for s,x in zip('AD',(p,q)):
    try:r[s]=gate(i,x)
    except (FileNotFoundError,KeyError,TypeError):r[s]=None
   if i==28 and all((x/'specific_lock.json').exists() for x in (p,q)):r['shared']=shared(p,q,29052)
   if i==9:
    r['anchors']=[get(x,'subset_choices')['anchor'] if (x/'subset_choices.json').exists() else None for x in (p,q)]
   if i==27:r['units']=[get(x,'sound_lock')[0] for x in (p,q)]
   exp.append(r)
put('expansion',exp)
for i in sorted(sum(groups.values(),[])):
 a=[r for r in exp if r['id']==f'M{i:03d}' and r['step']];print(i,len(a),sum(bool(r['A']) for r in a),sum(bool(r['D']) for r in a))
if 'partial' in sys.argv:sys.exit()
extra={}
for i in [6,7,8,9,12,13,24,25,27,28,33]:
 b='batch'+str(2 if i<=12 else 4 if i==33 else 3)
 p=E/b;q=L/b
 z={}
 for t in [29052,29042]:
  a=gate(i,p,t)
  assert a,(i,t)
  d=gate(i,q,t) if i not in [13,33] else None
  z[t]=dict(A=a,D=d)
  if i in [13,33]:
   for side in 'AD':
    folder=C/'expand'/('grammar' if i==13 else 'division')/'29052'/side
    z[t][side]=gate(i,folder,t)
   assert z[t]['A']
  if i==24:z[t]['fixed']=gate(24,q,t,'frozen_')
  if i==25:z[t]['diagnostic_fixed']=pos(get(q,'frozen_weighted'+str(t))['sim'],range(12,22))
  if i in [7,25]:z[t]['D']=None
  if i==27:z[t]['fixed']=gate(i,q,t,'fixed_')
  if i==28:z[t]['shared']=shared(p,q,t,True)
  if i==8:
   for k,name,x in [('matched_A','ai2matched','frozen'),('matched_D','matched','local'),('fixed','matched','frozen')]:
    v=get(q,name+str(t));z[t][k]=all(support(v[x+j]) for j in '01')
  if i==6:z[t]['fixed']=all(get(q,k+str(t))['hits'][0]>=10 for k in ['fixed_community','fixed_url'])
  if i in [13,33]:z[t]['diagnostic']=get(N,'fixed'+str(t))['D']['grammar' if i==13 else 'division']
 extra[f'M{i:03d}']=z
extra['M044']={t:{s:get(N,f'counter{s}{t}')['primary'][1]>0 and get(N,f'counter{s}{t}')['results']['204']['passed'] for s in 'AD'} for t in [29052,29042]}
put('supplement',extra)
