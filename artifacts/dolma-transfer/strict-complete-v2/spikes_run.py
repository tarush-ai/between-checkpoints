from core import *
from tasks import spikes
hold=torch.tensor(np.load(cache/'holdout.npy'),dtype=torch.long)
def choose(m):
 vals=[]
 for b in panel()[32:288,:64].split(16):
  m(b,lambda i,o,x,*args:vals.append(x.abs().amax(1)) if i==9 else None)
 ch=torch.cat(vals).mean(0).topk(3).indices
 pool=np.setdiff1d(np.arange(384),ch.numpy())
 return torch.cat([ch[None],torch.tensor(np.random.default_rng(1713).choice(pool,(5,3),replace=False))])
def data(m,g):
 vals=[];kl=[];hits=[];med=[];pos=[]
 for b in hold.split(16):
  q,_=spikes(m,b,g)
  v=q['edit'][:,0]
  kl.append(v[0]-v[1:].mean(0))
  a=q['spikes'][9,:,0]
  vals.append(a[:,1:]/a[:,:1])
 for b in fresh()[:128,:64].split(16):
  v=[];w=[];y=[]
  def hook(i,o,x,*args):
   h=x.abs().flatten(1).median(1).values
   v.append(x[:,:,g[0]]);w.append(h);y.append((x.abs()/h[:,None,None]>100).any(2).sum(1))
  m(b,hook)
  hits.append(torch.stack(v,1));med.append(torch.stack(w,1));pos.append(torch.stack(y,1))
 return torch.cat(vals).quantile(.5,dim=0),torch.cat(kl),torch.cat(hits),torch.cat(med),torch.cat(pos)
def score(q,ref):
 _,kl,x,h,y=q
 a=x[:,:,0];r=a[:,:,1:]/a[:,:,:1]
 stable=(abs(r/ref-1)<.2).all(2)
 joint=(a.abs()/h[:,:,None]>100).all(2)&(x.abs().argmax(2)==0).all(2)
 trans=(a.abs()>torch.maximum(a[:,0:1].abs(),a[:,-1:].abs())).all(2)
 event=(joint&stable&trans&(y<=3))[:,6:14].all(1)
 return dict(event=ci(event),KL=ci(kl),ref=ref.tolist(),joint=ci(joint[:,6:14].all(1)),stable=ci(stable[:,6:14].all(1)),ratios=r.quantile(torch.tensor([.05,.5,.95]),dim=0).tolist(),passed=ci(event)[1]>.01 and ci(kl)[1]>0),event.float()
for t in grid:
 a=model(t,'A');g=choose(a);u=data(a,g)
 x,e=score(u,u[0]);print(t,g[0].tolist(),x['event'],x['KL'])
 z=dict(A=x,groupA=g.tolist())
 if t==29052:
  assert x['passed'] and x['event'][0]==65/128 and g[0].tolist()==[315,14,367]
 if True:
  d=model(t,'D');h=choose(d);v=data(d,h)
  y,f=score(v,v[0]);w=v if torch.equal(h,g) else data(d,g)
  fixed,b=score(w,u[0])
  z.update(D=y,groupD=h.tolist(),fixed=fixed,delta=ci(f-e),deltaKL=ci(v[1]-u[1]),fixed_delta=ci(b-e),fixed_KL=ci(w[1]-u[1]))
  if not t:assert x==y==fixed and torch.equal(g,h)
 put(f'spike{t}',z)
