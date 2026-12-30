from core import *
torch.set_num_threads(1)
B=E/'batch3'
ns={'__name__':'transfer','__file__':str(B/'common.py')}
exec((B/'common.py').read_text(),ns)
exec((B/'people.py').read_text().replace('from common import *','').split('def slots')[0],ns)
src=(B/'routing.py').read_text().split('m = Decoder(29052)')[1]
edges=(B/'edges.py').read_text().split('for step in')[0].replace('from people import *','')
def run(m,lock=None):
 env=dict(ns,m=m,print=lambda *args,**kwargs:None,write=lambda k,v:env.update({k:v}))
 try:exec(src.split('for step in')[0],env)
 except StopIteration:return dict(unsupported='same-layer controls exhausted')
 def evaluate(choice):
  env.update(sel=choice[1],ctrl=choice[2],routing_lock=choice,load=lambda k:env[k])
  exec('for step in [29052]:'+src.split('m = Decoder(step)')[1],env)
  exec(edges,env)
  r=env['routing29052']
  for row in r[1:]:
   if 'swap' in row:
    f=row['fmt']
    row['edge']=ci(env['edges'](m,f)[0]-env['edges'](m,f,2)[0])
  return dict(rows=r,passed=all('swap' in row and min(x[1] for k in ['gap','control','excess','loss','edge'] for x in row[k])>0 and max(x[2] for x in row['swap'])<0 for row in r[1:]))
 q=env['routing_lock']
 return dict(choice=q,local=evaluate(q),fixed=evaluate(lock) if lock else None)
for t in grid:
 a=run(model(t,'A'))
 z=dict(A=a)
 if t==29052:assert a['local']['passed'] and a['choice'][1]==[[12,9]]
 if True:
  d=run(model(t,'D'),a.get('choice'))
  if not t:assert a.get('local')==d.get('local')
  z.update(D=d)
 put(f'names{t}',z);print(t,[v.get('local',{}).get('passed') for v in z.values()])
