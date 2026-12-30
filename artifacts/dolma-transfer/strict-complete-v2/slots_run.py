from core import *
torch.set_num_threads(1)
B=E/'batch3'
ns={'__name__':'transfer','__file__':str(B/'common.py')}
exec((B/'common.py').read_text(),ns)
exec((B/'people.py').read_text(),ns)
slots,axes,assess,N=[ns[k] for k in ('slots','axes','assess','N')]
pairs=np.array(read(B/'slotfix_lock.json')[1])
def run(m,extra=None):
 x=slots(m,N[:36],'At school, {} is {}. At school, {} is {}.')
 w=axes(x[:12])[1];edit=axes(x[12:24])
 score=assess(x[24:],axes(x[:12]),edit).mean(0)[:,[0,1,4,7,8,11,12]].amin(1)
 i=int(score.argmax())
 frames=[]
 for fmt in ['My friend {} is {}. My friend {} is {}.','People think {} is {}. People think {} is {}.']:
  c=slots(m,N[24:36],fmt).mean((0,1,2))
  frames.append((slots(m,pairs,fmt),c))
 def evaluate(i,w,e):
  a=torch.stack([assess(y,(c,w),e)[:,i] for y,c in frames],1)
  r=ci(a)
  return dict(ci=r,passed=all(min(row[k][1] for k in [0,1,2])>.75 and min(row[k][1] for k in [4,7,8,11,12])>0 for row in r)),a
 q=(i,w,edit)
 a,y=evaluate(*q);f,z=evaluate(*(extra or q))
 return dict(layer=i,score=score.tolist(),local=a,fixed=f),q,y,z
for t in grid:
 a,q,y,_=run(model(t,'A'))
 z=dict(A=a)
 if t==29052:assert a['layer']==11 and a['local']['passed']
 if True:
  d,_,v,w=run(model(t,'D'),q)
  if not t:assert a==d and torch.equal(y,v)
  z.update(D=d,delta=ci(v-y),fixed_delta=ci(w-y))
 put(f'slots{t}',z);print(t,[z[s]['local']['passed'] for s in z if s in ['A','D']])
