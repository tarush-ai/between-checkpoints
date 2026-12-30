from core import *
B=E/'batch5'
def unit(x):return F.normalize(x,dim=-1)
def part(file,start,end):
 s=(B/file).read_text()
 return s[s.index(start):].split(end)[0]
exec(part('trajectory.py','def spectrum','if __name__'))
exec(part('live.py','def js','def drift'))
exec(part('dynamics.py','def interval','def depth'))
exec(part('pairing.py','def paired','if __name__').replace('m = Decoder(st)','m = st').replace('np.load("panel.npy")','np.load(B/"panel.npy")').replace('torch.tensor(np.load(f"t{st}.npz")["core"][i])','local[i]'))
X=torch.tensor(np.load(B/'panel.npy'),dtype=torch.long)
anchor=torch.tensor(read(B/'anchor.json'))
m=model(29052,'A')
local,_,r=reader(m,X[:72],anchor)
assert torch.equal(local,anchor)
ref=r[:,11,0].numpy()
def stats(r):
 out=slopes(r.numpy())
 z={}
 for k in ['uniformfixed','uniformlocal']:
  y=out[k]
  z[k]={a:np.asarray(b).tolist() for a,b in y.items()}
  z[k]['pass']=np.where((y['agree']==1)&(y['clip']==1)&(np.array(y['excess'])[:,1]>0)&(np.array(y['unit'])[:,1]>0))[0].tolist()
 return z
assert len(stats(r)['uniformfixed']['pass'])==16
def logs(m):return m.logits(m(X[72:120,:32])[:,-1])
_,e=spectrum(m,None,None)
_,f=spectrum(model(2500,'A'),None,None)
assert float((e['spec'][21]-f['spec'][21]).abs().sum()/2)<.01
assert abs(float(js(logs(m),logs(model(2500,'A'))).mean())-.1258)<.001
put('dynamic-anchor',stats(r))
print('anchor passed')
prev={};first={};hist={s:{} for s in 'AD'}
for t in full:
 z={}
 for s in 'AD':
  m=model(t,s)
  prev[s],a=spectrum(m,prev.get(s),first.get(s))
  first.setdefault(s,prev[s])
  local,_,r=reader(m,X[:72],anchor)
  torch.manual_seed(520+t)
  q=paired(m)
  l=logs(m)
  diffs={j:dict(JS=ci(js(v,l),.025/325),tv=((a['spec']-u).abs().sum(1)/2).tolist()) for j,(u,v) in hist[s].items()}
  hist[s][t]=a['spec'],l
  z[s]=dict(metrics=stats(r),selection=local.tolist(),permuted=q,spans=diffs,**{k:v.tolist() for k,v in a.items()})
 if not t:assert z['A']==z['D']
 z['overlap']=[len(set(i)&set(j)) for i,j in zip(z['A']['selection'],z['D']['selection'])]
 print(t,[z[s]['metrics']['uniformfixed']['pass'] for s in 'AD'])
 put(f'dynamic{t}',z)
