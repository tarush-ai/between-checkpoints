from core import *
torch.set_num_threads(1)
B=E/'batch3'
ns={'__name__':'transfer','__file__':str(B/'common.py')}
exec((B/'common.py').read_text(),ns)
exec((B/'grammar.py').read_text(),ns)
units,new,*_=read(B/'final_lock.json')
def grammar(m):
 src=(B/'finalg.py').read_text().split('m = Decoder(step)')[1]
 env=dict(ns,m=m,units=units,new=new,i=5,sel=154,top=257,step=0,write=lambda *a:None,print=lambda *a,**k:None)
 exec('if True:'+src,env)
 rows=env['out']
 return dict(rows=rows,passed=all(r['z'][0]>2 and r['z'][1]<1 and min(r['ci'][k][j][1] for k in (0,5,6) for j in (0,1))>0 for r in rows))
C=E/'batch4'
pairs4=np.array(read(C/'divConfirmPairs.json'))
H=read(C/'divMoreLock.json')['choice'][2]
nums={'':{int(k):enc(str(k))[0] for k in np.unique(pairs4[:,:,2])}}
exec('def prompts'+(C/'arithmetic.py').read_text().split('def prompts')[1].split('def screen')[0])
exec('def evaluate'+(C/'heuristics.py').read_text().split('def evaluate')[1].split('if __name__')[0])
def division(m):
 def batch(h):return torch.cat([evaluate(m,x.reshape(-1,3),'/',h) for x in np.array_split(pairs4,8)])
 b=batch([])
 q=batch(H)-torch.stack([batch([j//1536*1536+(j+k)%1536 for j in H]) for k in (113,355,711,881,1267)]).mean(0)
 idx=(b==0).all(1)
 z=(q[:,0]-q[:,1])[idx]
 d=pairs4[idx.numpy(),0,1]
 return dict(clean=ci(1-b),supported=len(z),excess=ci(z) if len(z)>1 else None,byDivisor=ci([z[d==k].mean() for k in np.unique(d)]) if len(set(d))>1 else None)
for t in grid:
 z={}
 for s in 'AD':
  m=model(t,s)
  z[s]=dict(grammar=grammar(m),division=division(m))
 if t==29052:assert z['A']['grammar']['passed'] and z['A']['division']['supported']==787 and z['A']['division']['byDivisor'][1]>0
 if not t:assert z['A']==z['D']
 put(f'fixed{t}',z);print(t,[(v['grammar']['passed'],v['division']['supported']) for v in z.values()])
