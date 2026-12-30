from core import *
exec((O/'copying.py').read_text().split("m=model(29052,'A')")[0])
out={}
for t in full:
 x=[]
 for s in 'AD':
  m=model(t,s)
  v=[]
  for seed in range(806,814):
   a,b,y,c=sample(seed,32)
   g=test(a,y,c)[2]
   u,w=[g-test(a,y,c,(i,j,0))[2] for i,j in [(8,5),(9,0)]]
   v.append(torch.stack([u,w,u-w],1))
  x.append(torch.cat(v).view(-1,2,3).mean(1))
 out[t]={k:ci(v,.05/3) for k,v in zip(['A','D','delta'],[*x,x[1]-x[0]])}
 print(t,out[t]['delta'])
put('reliance',out)
