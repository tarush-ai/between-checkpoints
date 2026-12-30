from pathlib import Path
import json,sys,math
N=Path('artifacts/dolma-transfer/strict-complete-v2')
key=sys.argv[1]
# Compare selection identities and gate decisions separately from continuous statistics.
def extract(q):
 if key=='copy':return [[z['chosen'],z['chain']] for z in q['discovery']]+[[q[p][s][a] for a in ['copy','sender']] for s in 'AD' for p in '01']
 if key=='spike':return [q[k] for k in ['groupA','groupD']]+[q[k]['passed'] for k in ['A','D','fixed']]
 if key=='sink':return [v['heads'] for s in 'AD' for v in q[s]]
 if key=='context':return [[q[s]['copy']['passed'],q[s]['primary'],q[s]['repair']] for s in 'AD']
 if key=='position':return [[k for k,v in r.items() if v['passed']] for r in q['local']+[q['fixed']]]
 if key=='syntax':return [q['chosen'],[[k for k,v in r.items() if v['passed']] for r in q['results']]]
 if key=='fixed':return [[q[s]['grammar']['passed'],q[s]['division']['supported']] for s in 'AD']
 if key=='slots':return [[q[s]['layer'],q[s]['local']['passed']] for s in 'AD']+[q['D']['fixed']['passed']]
 if key=='agreement':return [[q[s].get('choice',{}).get('group'),q[s].get('local',{}).get('passed'),(q[s].get('fixed') or {}).get('passed')] for s in 'AD']
 if key=='words':return [[q[p]['passed'],q[p]['retained']] for p in '01']+[[r[1]<.001 and r[0][0]>0 for r in v] for v in q['previous']]
 if key=='output':return [[[k for k,v in r.items() if v['passed']] for r in list(q[s]['local'].values())+list((q[s].get('fixed') or {}).values())] for s in 'AD']
 raise ValueError(key)
def values(q):
 if key=='position':
  for row in q['local']+[q['fixed']]:
   for v in row.values():
    # no correlation is identified for a constant profile, still compare every mean and contrast
    v['rows']['homogeneous'].pop('corr')
  return q

 if key=='copy':return [q[p][s]['values'] for s in 'AD' for p in '01']
 if key=='spike':return [[q[s][k] for k in ['event','KL','ref']] for s in ['A','D','fixed']]
 if key=='context':return [[q[s]['raw'],q[s]['change'],q[s]['copy']['heads']] for s in 'AD']
 if key=='fixed':return [q[s]['division'] for s in 'AD']
 if key=='slots':return [q[s]['local']['ci'] for s in 'AD']
 if key=='output':return [q[s]['local'] for s in 'AD']
 if key=='words':return [q['previous'],q['previous_delta']]
 if key=='agreement':return [q[s].get('local',{}).get('replay',{}).get('test') for s in 'AD']
 return q
def compare(a,b):
 if isinstance(a,dict):
  assert a.keys()==b.keys()
  for k in a:compare(a[k],b[k])
 elif isinstance(a,list):
  assert len(a)==len(b)
  for u,v in zip(a,b):compare(u,v)
 elif type(a)==float:
  assert abs(a-b)<=.003+.0003*abs(a),(a,b)
  errors.append(abs(a-b))
 else:assert a==b,(a,b)
errors=[]
for t in [0,8750]:
 name=f'{key}{t}.json'
 a,b=[json.loads((p/name).read_text()) for p in [Path('baseline'),N]]
 assert extract(a)==extract(b),name
 compare(values(a),values(b))
out=dict(assay=key,states=[0,8750],comparisons=len(errors),max_abs=max(errors,default=0),same_decisions=True)
print(out)
Path(f'logs/{key}.bridge.json').write_text(json.dumps(out))
