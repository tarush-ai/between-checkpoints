from core import *
B=E/'batch3'
ns={'__name__':'assays','__file__':str(B/'common.py')}
for file in ['common','grammar','number']:
 src=(B/(file+'.py')).read_text().replace('from common import *','').replace('from grammar import *','')
 if file=='number':src=src.split('for step in')[0]
 exec(src,ns)
words=[(w,w+'s') for w in ns['regular']]
irr=ns['irr']
tests=[words[64:],irr,[p for p in irr if all(w.endswith('s') for w in p)],[p for p in irr if all(not w.endswith('s') for w in p)]]
def syntax(m):
 return [ns['morph'](m,words[:64],fmt) for fmt in ['Yesterday the {}','Today the {} near the door']]
def check(m,locks):
 res={}
 for n,q in enumerate(locks):
  for k in q:
   key=str((n,*k))
   if key in res:continue
   rows=[]
   if n:rows.extend(ns['morph'](m,w,'Apparently the {} by the window',k) for w in tests)
   fmt=['Here we see the {}','Maybe the {} inside the building'][n]
   rows.extend(ns['morph'](m,w,fmt,k) for w in [ns['regular2'],ns['pairs']])
   res[key]=dict(rows=rows,passed=all(r[1][1]>0 and r[3]<.05 for r in rows))
 return res
exec((D/'position.py').read_text().split('m = Decoder(29052)')[0])
def position(m):
 globals()["m"]=m
 a=features(panel()[32:64,:128],'natural')
 score=a.mean(0).var(0)/a.flatten(0,1).var(0)
 sel=sorted(set([divmod(int(u),1536) for u in score.topk(4).indices]+[(6,1198)]))
 return {k:a[:,:,k[0]*1536+k[1]].mean(0) for k in sel}
def held(m,sel):
 globals()["m"]=m
 return {mode:torch.cat([features(b,mode,mode=='shift',sel) for b in fresh()[384:512].split(16)]) for mode in ['natural','first','eos','period','random','homogeneous','shift']}
def score(x,sel,refs):
 out={}
 for k,r in refs.items():
  j=sel.index(k)
  rows={}
  for mode,z in x.items():
   a=z[:,:,j]
   h=a.mean(0)
   rows[mode]=dict(profile=h.tolist(),corr=float(torch.corrcoef(torch.stack([h,r]))[0,1]),contrast=ci(a[:,r.argmax()]-a[:,r.argmin()],.05/len(refs)),delta_max=float((a-x['natural'][:,:,j]).abs().max()))
  out[str(k)]=dict(ref=r.tolist(),rows=rows,passed=all(rows[v]['corr']>.8 and rows[v]['contrast'][1]>0 for v in list(rows)[:5]) and rows['shift']['delta_max']<1e-4)
 return out
hist=[(20695,-1),(24547,-1)]
for t in grid:
 ms=[model(t,s) for s in 'AD']
 q=list(map(syntax,ms))
 locks=[sorted(set(v)) for v in zip(hist,*q)]
 y=[check(m,locks) for m in ms]
 if t==29052:assert q[0]==hist and all(y[0][str((i,*k))]['passed'] for i,k in enumerate(hist))
 if not t:assert y[0]==y[1] and q[0]==q[1]
 print(t,q,[[k for k,v in a.items() if v['passed']] for a in y])
 put(f'syntax{t}',dict(chosen=q,results=y))
 refs=list(map(position,ms))
 sel=sorted(set().union(*refs))
 vals=[held(m,sel) for m in ms]
 z=[score(x,sel,r) for x,r in zip(vals,refs)]
 if t==29052:assert z[0]['(6, 1198)']['passed']
 if not t:assert z[0]==z[1]
 out=dict(local=z,fixed=score(vals[-1],sel,refs[0]))
 if len(ms)==2:out['delta']={str(k):ci((vals[1]['natural']-vals[0]['natural'])[:,:,sel.index(k)]) for k in sel}
 print(t,[[k for k,v in a.items() if v['passed']] for a in z])
 put(f'position{t}',out)
