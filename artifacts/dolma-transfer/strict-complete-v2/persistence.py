from core import *
ds=[read(O/f'dynamic{t}.json') for t in full]
d=read(O/'reference-coupling.json')
def onset(a):
 return [next(([full[j-1] if j else None,full[j]] for j in range(24) if all(i in x['pass'] for x in a[j:])),None) for i in range(16)]
out={}
for s in 'AD':
 fixed=[v[s]['metrics']['uniformfixed'] for v in ds]
 local=[v[s]['metrics']['uniformlocal'] for v in ds]
 own=fixed if s=='A' else [d['states'][str(t)] for t in full]
 for q in own:
  assert all(q['finite'][k]==1 for k in q['pass'])
 a=np.array([v[s]['spec'] for v in ds])
 tv=np.abs(a[:,None]-a[None,:]).sum(-1)/2
 ends=[model(t,s) for t in full[-3:]]
 rows=[]
 def w(m,j):return m.layer(j%16,'ff_out' if j>=16 else 'attn_out').flatten()
 for j in range(32):
  start=next((k for k in range(21) if tv[k:,k:,j].max()<=.01),None)
  rows.append(dict(index=j,start=start,passed=False))
 for k in sorted({r['start'] for r in rows if r['start'] is not None}):
  m=model(full[k],s)
  for r in rows:
   if r['start']!=k:continue
   j=r['index'];v=w(m,j)
   changes=[float((F.normalize(v,dim=0)-F.normalize(w(e,j),dim=0)).norm()) for e in ends]
   js=[z[s]['spans'][str(full[k])]['JS'] for z in ds[-3:]]
   prior=float(tv[max(0,k-1):,max(0,k-1):,j].max())
   r.update(window=[full[k-1] if k else None,full[k]],prior=prior,maximum=float(tv[k:,k:,j].max()),movement=changes,js=js,passed=prior>.01 and min(changes)>.05 and min(x[1] for x in js)>.001)
 out[s]=dict(own=onset(own),local=onset(local),frozen_A=onset(fixed),spectra=rows)
 print(s,out[s]['own'],sum(q['passed'] for q in rows))
assert out['A']['own']==read(E/'batch5/timing.json')['uniformfixed']['onset']
assert [v['window'] for v in out['A']['spectra']]==[v['window'] for v in read(E/'batch5/windows.json')]
put('persistence',out)
