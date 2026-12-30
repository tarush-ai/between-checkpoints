from pathlib import Path
import sys,platform
O=Path(__file__).resolve().parent
E=Path('experiments/dolma').resolve()
sys.path[:0]=[str(E/'batch1'),str(E),str(E/'batch4')]
from common import *
torch.set_num_threads(1)
torch.use_deterministic_algorithms(True)
R=cache.parent/'reference'
def read(p):return json.loads(Path(p).read_text())
def put(name,obj):(O/(name+'.json')).write_text(json.dumps(obj,indent=1,allow_nan=False))
refs=read(R/'archive/manifest.json')['refs']
verified=read(R/'verified.json')
import os
full=[*range(0,28751,1250),29042,29052]
grid=[29052,29042,*range(10000,28751,1250)]
if os.getenv('BC_STEPS'):grid=list(map(int,os.environ['BC_STEPS'].split(',')))
assert sorted(map(int,refs))==full
def model(t,s):
 r=refs[str(t)]
 if s=='A':
  p=cache/r['local']/'model.safetensors'
  assert digest(p)==r['file']==steps[t]['weight_sha256']
  w={k.removeprefix('model.'):v for k,v in load_file(p).items()}
 else:
  k=f'out/Reference/step{t}-unsharded/model.pt'
  p=R/'archive'/k
  assert [p.stat().st_size,digest(p)]==verified[k]
  w=torch.load(p,weights_only=True,map_location='cpu')
 assert len(w)==99 and w.keys()==r['tensors'].keys()
 assert all(v.dtype==torch.float32 and list(v.shape)==r['tensors'][k][1] for k,v in w.items())
 m=Decoder.__new__(Decoder)
 m.w={k.removeprefix('transformer.'):v for k,v in w.items()}
 return m
if __name__=='__main__':
 inputs=[E/'decoder.py',cache/'panel.npy',cache/'replacement.npy',cache/'vocab.json',cache/steps[29052]['revision']/'tokenizer.json',*E.glob('batch*/*.npy')]
 put('inputs',{str(p):digest(p) for p in inputs})
 info={}
 for t in [0,*grid,*full[1:8]]:
  k=f'out/Reference/step{t}-unsharded/model.pt'
  if k not in verified:
   info[t]='missing verified D'
   continue
  a,d=model(t,'A'),model(t,'D')
  info[t]=dict(A=refs[str(t)]['file'],D=verified[k][1])
  if t==0:
   assert all(torch.equal(v.view(torch.int32),d.w[k].view(torch.int32)) for k,v in a.w.items())
  x=fresh()[960:992,:33]
  def run(m):
   z=[]
   y=m(x[:,:-1],lambda i,o,y,p,A,*args:z.extend([p[0,-1].clone(),A[0,:,-1].clone()]))
   return m.logits(y),z
  u,z=run(a);v,w=run(d)
  if t==0:assert torch.equal(u,v) and all(torch.equal(l,r) for l,r in zip(z,w))
  us,vs=u.double().log_softmax(-1),v.double().log_softmax(-1)
  def ce(h):return -h.gather(2,x[:,1:,None]).mean(1).flatten()
  mid=torch.logaddexp(us,vs)-math.log(2)
  js=((us.exp()*(us-mid)+vs.exp()*(vs-mid)).sum(-1)/2).mean(1)
  info[t].update(CE_A=ci(ce(us)),CE_D=ci(ce(vs)),delta=ci(ce(vs)-ce(us)),JS=ci(js))
  print(t,info[t],flush=True)
  put('pairs',info)
  del a,d,u,v,us,vs,mid
 put('pairs',info)
 print(platform.platform(),torch.__version__)
