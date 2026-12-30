from core import *
B=E/'batch5'
ns={'__name__':'control','__file__':str(E/'batch3/common.py')}
exec((E/'batch3/common.py').read_text(),ns)
exec((E/'batch2/replay.py').read_text().split('if __name__')[0].replace('from base import *',''),ns)
exec('class Live'+(B/'live.py').read_text().split('class Live')[1].split('def unit')[0],ns)
exec('frames ='+(B/'tasks5.py').read_text().split('frames =')[1].split('def discover')[0],ns)
Test=ns['Test']
def analyse(net,keys):
 a=Test(net,1,1)
 z=a.test(dict(standing=keys,backup=[]),{})
 def cl(v):return v.reshape(-1,4).mean(1)
 def interval(x):return ci(x,.025/16)
 out={}
 for k in keys:
  full,half,sham,rev=[torch.stack([cl(v) for v in z[mode+str(k)]]) for mode in ['full','half','sham','reverse']]
  contrasts=torch.stack([full[4]-sham[4],full[2]-sham[2],full[2]-half[2],half[2]-.25*full[2],.75*full[2]-half[2],full[3]-sham[3]],1)
  v=dict(full=interval(full.T),half=interval(half.T),reverse=interval(rev.T),sham=interval(sham.T),controls=interval(contrasts))
  v['passed']=v['full'][0][2]<0 and v['reverse'][2][2]<0 and v['half'][2][1]>0 and min(q[1] for q in v['controls'][:5])>0
  out[k]=v
 return dict(competence=ci(a.clean.view(-1,2,2).mean(1),.025/4),primary=ci(cl(a.clean)-cl(z['full']),.025/2),results=out)
locks={}
for s in 'AD':
 m=model(29052,s)
 locks[s]=Test(m,0,1).candidates()['standing']
 for t in [29052,29042]:
  z=analyse(model(t,s),sorted(set(locks[s]+locks['A']+[204])))
  if s=='A':assert z['results'][204]['passed']
  put(f'counter{s}{t}',dict(selected=locks[s],**z));print(t,s,locks[s],z['results'][204]['passed'])
