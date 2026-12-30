import os,sys,runpy,torch
from pathlib import Path
base=Path('artifacts/dolma-transfer/strict-complete-v2').resolve()
sys.path.insert(0,str(base))
gpu=torch.cuda.is_available()
if gpu:
 torch.set_default_device('cuda')
 torch.backends.cuda.matmul.allow_tf32=False
 torch.backends.cudnn.allow_tf32=False
 torch.backends.cuda.enable_flash_sdp(False)
 torch.backends.cuda.enable_mem_efficient_sdp(False)
 original=torch.Tensor.numpy
 torch.Tensor.numpy=lambda self,*a,**k:original(self.detach().cpu(),*a,**k)
 def fixed_rng(f):
  def call(*a,**k):
   if k.get('generator') is not None and k['generator'].device.type=='cpu':
    k['device']='cpu'
    return f(*a,**k).cuda()
   return f(*a,**k)
  return call
 for name in ['rand','randn','randperm','randint']:setattr(torch,name,fixed_rng(getattr(torch,name)))
import core
if gpu:
 old=core.model
 def moved(t,s):
  m=old(t,s)
  m.w={k:v.cuda() for k,v in m.w.items()}
  return m
 core.model=moved
sys.argv=sys.argv[1:]
print(sys.argv,core.device,flush=True)
if sys.argv[0]=='lockedslots':
 s=(base/'slots_run.py').read_text().split('for t in grid:')[0].replace('def run(m,extra=None):','def run(m,extra=None,own=None):').replace(' a,y=evaluate(*q);',' if own is not None:q=own;i=q[0]\n a,y=evaluate(*q);')
 env={}
 exec(s,env)
 run=env['run']
 a,d=[run(core.model(29052,x))[1] for x in 'AD']
 u,_,x,_=run(core.model(29042,'A'),own=a)
 v,_,y,z=run(core.model(29042,'D'),a,d)
 import json
 (base/'locked/slots29042.json').write_text(json.dumps(dict(A=u,D=v,delta=core.ci(y-x),fixed_delta=core.ci(z-x))))
else:runpy.run_path(str(base/(sys.argv[0]+'.py')),run_name='__main__')
