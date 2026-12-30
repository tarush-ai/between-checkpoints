from pathlib import Path
import sys,subprocess,os,concurrent.futures
N=Path(__file__).resolve().parents[1]/'strict-complete-v2'
if len(sys.argv)!=2:
 raise SystemExit('Run suffix.py for 0, 1, 2, 3 and spans, then join, in the same output directory.')
sys.path.insert(0,str(N))
from core import *
O=Path('suffix');O.mkdir(exist_ok=True)
src=(N/'dynamics.py').read_text()
exec(src.split('prev={};')[0])
key=sys.argv[1]
if key=='spans':
 prev={};first={};hist={s:{} for s in 'AD'}
 for t in full:
  z={}
  for s in 'AD':
   m=model(t,s)
   prev[s],a=spectrum(m,prev.get(s),first.get(s))
   first.setdefault(s,prev[s])
   l=logs(m)
   diffs={j:dict(JS=ci(js(v,l),.025/325),tv=((a['spec']-u).abs().sum(1)/2).tolist()) for j,(u,v) in hist[s].items()}
   hist[s][t]=a['spec'],l
   z[s]=dict(spans=diffs,**{k:v.tolist() for k,v in a.items()})
  (O/f'spans{t}.json').write_text(json.dumps(z))
  print('spans',t)
elif key=='join':
 for t in full:
  z=read(O/f'spans{t}.json')
  old=read((Path('baseline') if t<=17500 else O)/f'dynamic{t}.json')
  for s in 'AD':
   for k in ['selection','permuted','metrics']:z[s][k]=old[s][k]
  z['overlap']=[len(set(i)&set(j)) for i,j in zip(z['A']['selection'],z['D']['selection'])]
  (O/f'dynamic{t}.json').write_text(json.dumps(z,allow_nan=False))
 (O/'reference-coupling.json').write_bytes((N/'reference-coupling.json').read_bytes())
 exec((N/'persistence.py').read_text().replace('from core import *','').replace("put('persistence',out)","(O/'persistence.json').write_text(json.dumps(out))"))
else:
 for t in full[15+int(key)::4]:
  z={}
  for s in 'AD':
   m=model(t,s)
   local,_,r=reader(m,X[:72],anchor)
   torch.manual_seed(520+t)
   q=paired(m)
   z[s]=dict(metrics=stats(r),selection=local.tolist(),permuted=q)
  (O/f'dynamic{t}.json').write_text(json.dumps(z,allow_nan=False))
  print('reader',t)
