from core import *
exec((O/'dynamics.py').read_text().split('anchor=torch.tensor')[0])
exec('def stats(r):'+(O/'dynamics.py').read_text().split('def stats(r):')[1].split('assert len(stats')[0])
anchor,_,r=reader(model(29052,'D'),X[:72],None)
ref=r[:,11,0].numpy()
out=dict(anchor=anchor.tolist(),sign=ref[:,0].tolist(),states={})
for t in [29052,29042,*full[:-2]]:
 local,_,r=reader(model(t,'D'),X[:72],anchor)
 out['states'][t]=stats(r)['uniformfixed']
 print(t,out['states'][t]['pass'],flush=True)
 put('reference-coupling',out)
