"""Exploratory M015 rediscovery. Fixed token 457. First 256 discovery hosts, same substitution contrast as confirmation."""
from core import *
exec((O/'words.py').read_text().split('def previous')[0])
exec('def test(d):'+(O/'words.py').read_text().split('def test(d):')[1].split('def evaluate')[0])
def sample(m):
 b=disc[:,:32].clone()
 b[b[:,-2]==457,-2]=13
 q=b.clone();q[:,-2]=457
 r=torch.cat([layers(m,x)[:,-1].clone() for x in torch.cat([q,b]).split(8)])
 x=r[:256]-r[256:]
 score=x.mean(0)/x.std(0).clamp_min(1e-8)
 u=int(score.abs().argmax())
 return [u,int(score[u].sign()),float(score[u]),float(-score.abs().topk(2).values.diff())]
def evaluate2(m,candidates):
 x=torch.tensor(np.load(cache/'replacement.npy'),dtype=torch.long)
 idx=torch.tensor(pairs.flatten())
 ids=[c[0] for c in candidates]
 z=torch.cat([layers(m,b)[:,:,ids].clone() for b in x[idx//63].split(8)])
 vals=z[torch.arange(len(idx)),idx%63+1].reshape(-1,2,len(ids))
 b=hosts[128:384,:32].clone()
 b[b[:,-2]==457,-2]=13
 q=b.clone();q[:,-2]=457
 v=torch.cat([layers(m,h)[:,-1,ids].clone() for h in torch.cat([q,b]).split(16)])
 return [[test(sign*d) for d in (vals[:,0,j]-vals[:,1,j],v[:256,j]-v[256:,j])] for j,(_,sign,*_) in enumerate(candidates)]
for t in [0,29052,29042,*range(1250,28751,1250)]:
 ms=[model(t,s) for s in 'AD']
 picks=list(map(sample,ms))
 if t==29052:final=picks
 q=picks+[[1944,1]]+(final if t==29042 else [])
 a,d=[evaluate2(m,q) for m in ms]
 if t==0:assert a==d and picks[0]==picks[1]
 if t in (29052,29042):
  for i,x in enumerate([a,d]):assert np.allclose(np.array([u[0] for u in x[2]]),[u[0] for u in read(O/f'words{t}.json')['previous'][i]],atol=1e-4)
 put(f'lag{t}',dict(picks=q,A=a,D=d))
 print(t,picks,flush=True)
