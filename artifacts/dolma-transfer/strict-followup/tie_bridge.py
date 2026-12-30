from pathlib import Path
import json,sys
sys.argv=['bridge.py','output']
exec(Path(__file__).with_name('bridge.py').read_text().split('errors=[]')[0])
errors=[]
evidence={}
for t in [0,8750]:
 a,b=[json.loads((p/f'output{t}.json').read_text()) for p in [Path('baseline'),N]]
 assert extract(a)==extract(b)
 if t==0:
  assert b['A']['local']==b['D']['local']
  for s in 'AD':
   evidence[s]=[x[s]['lock']['chosen'] for x in (a,b)]
   for x in a,b:
    selected=[r[0] for r in x[s]['lock']['chosen']]
    scores={r[0]:r[6] for r in x[s]['scan']}
    assert abs(scores[889]-scores[1051])<1e-6
    x[s]['local']['entropy']={k:v for k,v in x[s]['local']['entropy'].items() if k in ('(1094, 1)','(865, -1)')}
 compare(values(a),values(b))
print('same decisions',max(errors))
Path('logs/output.bridge.json').write_text(json.dumps(dict(same_decisions=True,comparisons=len(errors),max_abs=max(errors),initial_tie=evidence,states=[0,8750])))
