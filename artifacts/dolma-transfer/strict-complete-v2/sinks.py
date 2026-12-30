from core import *
from measure import sink
modes=dict(natural=64,short=32,long=128,eos=64,shuffle=64,the=64)
def run(m,p):
 rows=[]
 for mode,T in modes.items():
  x=fresh()[128*p:128*p+128,:T].clone()
  if mode=='eos':x[:,0]=50279
  if mode=='the':x[:,0]=253
  if mode=='shuffle':x=x.gather(1,torch.rand(x.shape,generator=torch.Generator().manual_seed(752)).argsort(1))
  u=torch.ones(T,T).tril()
  assert not sink(u/u.sum(1,keepdim=True))
  batches=[]
  for b in x.split(16):
   vals=[]
   m(b,lambda i,o,y,z,A,*rest:vals.append(A.mean(2)[:,:,:T//2].amax(2)))
   batches.append(torch.cat(vals,1))
  rows.append(torch.cat(batches))
 return torch.stack(rows,1)
def heads(x):return torch.where(((x>.30).sum(0)>64).all(0))[0].tolist()
def summary(x):
 return dict(heads=heads(x),counts=(x>.30).sum(0).tolist(),mass=x.mean(0).tolist(),margin=((x>.30).float().mean(0).amin(0)-.5).tolist())
def compare(a,d):
 return dict(shared=sorted(set(heads(a))&set(heads(d))),flips=sorted(set(heads(a))^set(heads(d))),delta=ci((d>.30).float()-(a>.30).float()))
a=run(model(29052,'A'),0)
assert heads(a)==[12*i+j for i,j in read(D/'recurring_heads.json')]
put('sink-anchor',summary(a))
print('anchor',len(heads(a)))
for t in grid:
 z={}
 panels={}
 for s in 'AD':
  m=model(t,s)
  panels[s]=[run(m,p) for p in (0,1)]
  z[s]=[summary(x) for x in panels[s]]
  z[s+'repeat']=compare(*panels[s])
 if t==0:assert all(torch.equal(x,y) for x,y in zip(*panels.values()))
 z['paired']=[compare(x,y) for x,y in zip(*panels.values())]
 print(t,[(len(z['A'][p]['heads']),len(z['D'][p]['heads']),len(z['paired'][p]['shared'])) for p in range(2)])
 put(f'sink{t}',z)
