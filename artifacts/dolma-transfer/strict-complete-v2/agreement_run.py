from core import *
def run(m,extra=None):
 env={'__name__':'transfer','Decoder':lambda step:m}
 src=(D/'agreement.py').read_text().replace('from common import *','')
 env.update(globals());env.update(Decoder=lambda step:m,write=lambda name,data:env.update({name:data}),print=lambda *a,**k:None)
 try:exec(src.split('for step in [29052')[0],env)
 except ValueError as exc:
  if 'high <= 0' in str(exc):return {'unsupported':str(exc)}
  raise
 def evaluate(lock):
  env.update(group=lock['group'],control=lock['control'],choices=lock)
  exec('for step in [29052]:'+src.split('for step in [29052, 29042]:')[1],env)
  live=(D/'live.py').read_text().split('for step in [29052, 29042]:')[1]
  # Sum donor deltas if multiple heads occupy one layer.
  live=live.replace('for l, j in choices[label]:','h = h.clone()\n                        for l, j in choices[label]:').replace('x[:, -1] = mlp(', 'h[:, -1] += F.linear(delta, m.layer(i, "attn_out")[:, s])\n                            x[:, -1] = mlp(').replace('+ F.linear(delta, m.layer(i, "attn_out")[:, s]),',',')
  exec('for step in [29052]:'+live,env)
  r=env['agreement29052']['test']
  ok=all(np.array(r[k]['by_distractor'])[...,1].min()>0 for k in ('base','control','complement')) and np.array(r['swap']['by_distractor'])[...,2].max()<0 and np.array(env['live29052']['test']['group']['cells'])[...,2].max()<0
  return dict(passed=bool(ok),replay=env['agreement29052'],live=env['live29052'])
 q=env['agreement_choices']
 return dict(choice=q,local=evaluate(q),fixed=evaluate(extra) if extra else None)
for t in grid:
 a=run(model(t,'A'))
 if t==29052:assert a['local']['passed'] and a['choice']['group']==[(12,7),(15,6)]
 z={'A':a}
 if True:
  d=run(model(t,'D'),a.get('choice'))
  z['D']=d
  if not t:assert a.get('local')==d.get('local') and a.get('choice')==d.get('choice')
 print(t,[(k,v.get('local',{}).get('passed')) for k,v in z.items()])
 put(f'agreement{t}',z)
