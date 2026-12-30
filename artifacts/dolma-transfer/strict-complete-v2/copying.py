from core import *
src=(D/'induction.py').read_text().split('a, b, y, c = sample(703')[0]
exec(src.replace('out = m(ids, hook)[:, -1]', '''out = m(ids, hook)[:, -1]
    if probability:
        return m.logits(out).log_softmax(1).gather(1,y[:,None]).flatten()'''))
probability=False
def discover(net):
 global m
 m=net
 a,b,y,c=sample(703,48)
 s,d,g,n=test(a,y,c)
 t,e,f,_=test(b,y,c)
 ex=(s-t).mean(0)
 heads=sorted([(float(ex[i,j]),i,j) for i,j in np.ndindex(16,12) if ex[i,j]>.03],reverse=True)
 def ctrl(i,j):
  return min([k for k in range(12) if ex[i,k]<.03],key=lambda k:abs(float(n[:,i,k].mean()-n[:,i,j].mean())),default=None)
 pool=[]
 for _,i,j in heads[:8]:
  k=ctrl(i,j)
  if k is not None:pool.append((float((g-test(a,y,c,(i,j,0))[2]).mean()),i,j,k))
 chosen=[v[1:] for v in sorted(pool,reverse=True)[:2]]
 for v in pool:
  if v[1:3]==(6,11) and v[1:] not in chosen:chosen.append(v[1:])
 send=[];chain=[]
 if heads:
  _,i,j=heads[0]
  lag=[]
  m(panel()[288:352,:64],lambda l,o,x,p,A,*args:lag.append(A.diagonal(-1,dim1=-2,dim2=-1).mean(-1).mean(0)))
  for l,h in np.ndindex(i,12):
   if lag[l][h]>.25:send.append((float((s[:,i,j]-test(a,y,c,(l,h,1))[0][:,i,j]).mean()),l,h))
  if send:chain=[(i,j,*max(send)[1:])]
 return dict(ex=ex.tolist(),pool=pool,chosen=chosen,send=send,chain=chain)
def confirm(net,choice,extra,p):
 global m,probability
 m=net
 candidates=sorted(set(choice['chosen']+extra['chosen']+[(8,5,0)]))
 chains=sorted(set(choice['chain']+extra['chain']+[(6,11,5,10)]))
 data={}
 def add(k,v):data.setdefault(k,[]).append(v)
 for seed in range(806+p*1000,814+p*1000):
  a,b,y,c=sample(seed,32)
  s,d,g,n=test(a,y,c);t,e,f,_=test(b,y,c)
  add('base',g-f)
  cache2={}
  def ab(i,j):
   if (i,j) not in cache2:cache2[i,j]=g-test(a,y,c,(i,j,0))[2],f-test(b,y,c,(i,j,0))[2]
   return cache2[i,j]
  for i,j,k in candidates:
   u,v=ab(i,j);w,z=ab(i,k)
   add(str((i,j,k)),torch.stack([s[:,i,j]-t[:,i,j],d[:,i,j],u,u-v,u-v-w+z,u-w,d[:,i,j]-e[:,i,j],v,w,z],1))
  for i,j,l,h in chains:
   u,v,w=[s[:,i,j]-test(a,y,c,(l,h,r))[0][:,i,j] for r in (1,2,3)]
   add(str((i,j,l,h)),torch.stack([s[:,i,j]-t[:,i,j],u,u-v,u-w],1))
 probability=True
 for seed in range(901+p*1000,905+p*1000):
  rng=np.random.default_rng(seed)
  a=torch.tensor(np.stack([rng.choice(np.arange(2,50254),25,replace=False) for _ in range(32)]))
  x=torch.cat([torch.full((32,1),50279),a[:,:24],a[:,:12]],1)
  lp=test(x,a[:,12],a[:,24])
  for i,j in sorted(set((i,j) for i,j,k in candidates)):
   add(str((i,j)),lp-test(x,a[:,12],a[:,24],(i,j,0)))
 probability=False
 raw={k:torch.cat(v).reshape(-1,2,*v[0].shape[1:]).mean(1) for k,v in data.items()}
 vals={k:ci(v,.05/max(1,len(choice['chosen']))) for k,v in raw.items()}
 def passes(q):
  return vals['base'][1]>0 and min(v[1] for v in vals[str(q)][:6])>0 and vals[str(q[:2])][1]>0
 return dict(values=vals,copy=[q for q in candidates if passes(q)],sender=[q for q in chains if min(v[1] for v in vals[str(q)])>0]),raw
m=model(29052,'A')
q=discover(m)
print(q['chosen'],q['chain'])
z,_=confirm(m,q,q,0)
assert (8,5,0) in z['copy'] and (6,11,5,10) in z['sender']
assert abs(z['values']['(8, 5, 0)'][4][0]-read(D/'induction29052.json')['8.5_excess'][0])<.0001
put('copy-anchor',[q,z])
for t in grid:
 a,d=[model(t,s) for s in 'AD']
 u,v=map(discover,[a,d])
 out=dict(discovery=[u,v])
 for p in range(2):
  x,b=confirm(a,u,v,p);y,c=confirm(d,v,u,p)
  if not t:assert u==v and x==y
  out[p]=dict(A=x,D=y,delta={k:ci(c[k]-b[k],.05/3) for k in b})
  print(t,p,[(set(q['chosen'])&set(r['copy']),set(q['chain'])&set(r['sender'])) for q,r in [(u,x),(v,y)]])
  put(f'copy{t}',out)
