from core import *
from lexical import early
from collections import Counter
from scipy.stats import binomtest
disc=panel()[32:288,:128]
freq=Counter(disc.flatten().tolist())
full=Counter(panel()[32:288].flatten().tolist())
norm=[s.lower().strip() for s in vocab]
old=read(D/'lex29052.json')
hist=read(D/'word_choices.json')
hosts=fresh()
pairs=np.array(old['previous']['pairs'])
def layers(m,x):
 it=early(m,x)
 return torch.cat([next(it)[1] for _ in range(2)],-1)
def discover(m):
 x=torch.cat([layers(m,b) for b in disc.split(8)]).flatten(0,1)
 y=torch.stack([torch.isin(disc.flatten(),torch.tensor([i for i,n in enumerate(norm) if n==w])) for w,*_ in hist]).float()
 r=F.normalize(y-y.mean(1,True))@F.normalize(x-x.mean(0),dim=0)
 return {w:[int(a.abs().argmax()),int(a[a.abs().argmax()].sign()),float(a.abs().max()),float(-a.abs().topk(2).values.diff())] for (w,*_),a in zip(hist,r)}
def previous(m):
 x=torch.tensor(np.load(cache/'replacement.npy'),dtype=torch.long)
 idx=torch.tensor(pairs.flatten())
 z=torch.cat([layers(m,b)[:,:,1944].clone() for b in x[idx//63].split(8)])
 vals=z[torch.arange(len(idx)),idx%63+1].view(-1,2)
 b=hosts[128:384,:32].clone()
 b[b[:,-2]==457,-2]=13
 q=b.clone();q[:,-2]=457
 v=torch.cat([layers(m,h)[:,-1,1944].clone() for h in torch.cat([q,b]).split(16)])
 return [vals[:,0]-vals[:,1],v[:256]-v[256:]]
def test(d):
 null=np.random.default_rng(193).choice([-1,1],(10000,len(d)))@d.numpy()/len(d)
 return [ci(d),float((1+(null>=float(d.mean())).sum())/10001)]
def evaluate(m,a,p):
 out={};raw={}
 for w,u,sign,_ in hist:
  candidates=sorted(set([(u,sign),*[tuple(q[w][:2]) for q in a]]))
  ids=[i for i,n in enumerate(norm) if n==w and (freq[i] or w=='the')]
  table={}
  for v in ids+[None]:
   supplement=v is None
   f=full if supplement else freq
   if supplement:v=max((i for i in full if norm[i]==w),key=full.get)
   c=min((i for i in f if norm[i]!=w and (supplement or norm[i].isalpha())),key=lambda i:abs(f[i]-f[v]))
   h=p*512+256*int(supplement)
   b=hosts[h:h+128,:24 if supplement else 16].repeat(2,1)
   b[:128,-1]=v;b[128:,-1]=c
   z=torch.cat([layers(m,q)[:,-1,[j for j,_ in candidates]] for q in b.split(16)])
   for (j,r),diff in zip(candidates,(z[:128]-z[128:]).T):
    key=f'{w}/{j}/{r}'
    label='frequency' if supplement else vocab[v]
    wins=int((r*diff>0).sum())
    alpha=.005 if supplement else .0005
    n=int((hosts==v).sum())
    table.setdefault(key,{})[label]=dict(ids=[v,c],counts=[f[v],f[c]],natural=n,wins=wins,ties=int((diff==0).sum()),lower=binomtest(wins,128).proportion_ci(1-alpha).low,effect=ci(r*diff,alpha),supported=bool(n and f[v]))
    raw[key+'/'+label]=r*diff
  for key,rows in table.items():
   supported=[y for k,y in rows.items() if k!='frequency' and y['supported']]
   out[key]=dict(rows=rows,passed=len(supported)>=2 and min(y['lower'] for y in supported+[rows['frequency']])>.90)
 return out,raw
m=model(29052,'A')
a=discover(m)
assert all(a[w][:2]==[j,r] for w,j,r,_ in hist)
o,_=evaluate(m,[a],0)
assert o['the/443/1']['passed']
prev=list(map(test,previous(m)))
assert all(v[1]<.001 for v in prev) and abs(prev[0][0][0]-1.5223689)<.0001
put('word-anchor',dict(discovery=a,variants=o,previous=prev))
print('anchor',prev)
for t in grid:
 ms=[model(t,s) for s in 'AD']
 choices=list(map(discover,ms))
 pv=list(map(previous,ms))
 z=dict(discovery=choices,previous=[list(map(test,p)) for p in pv],previous_delta=[ci(y-x) for x,y in zip(*pv)])
 for p in range(2):
  (a,u),(d,v)=[evaluate(m,choices,p) for m in ms]
  if not t:assert choices[0]==choices[1] and a==d and z['previous'][0]==z['previous'][1]
  sets=[[f'{w}/{j}/{r}' for w,(j,r,*_) in c.items() if o[f'{w}/{j}/{r}']['passed']] for c,o in zip(choices,[a,d])]
  z[p]=dict(A=a,D=d,passed=sets,retained=[k for k in sets[0] if d[k]['passed']],delta={k:ci(v[k]-u[k],.0005) for k in u})
  print(t,p,sets,z[p]['retained'],z['previous'])
 put(f'words{t}',z)
