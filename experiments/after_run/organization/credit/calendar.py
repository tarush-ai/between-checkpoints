"""Calendar comparisons after both masked checks, no extra observations."""
import torch as t
import torch.nn.functional as nn

dev = "cuda"
F = t.float64
I = t.long
def T(x,dtype=F):return t.tensor(x,dtype=dtype,device=dev)
def ar(n):return t.arange(n,device=dev)
def quant(x,axis=0):
    return t.nanquantile(x.double(),T([.025,.5,.975]),dim=axis)
def close(a,b,eps=1e-10):
    assert a.shape==b.shape and t.allclose(a,b,rtol=1e-9,atol=eps,equal_nan=True),'independent comparison'
def dot(x, y):
    return (x * y).sum(-1)
def rng(n=619801):
    return t.Generator(device=dev).manual_seed(n)
def join2(*v):return t.stack(v,-1)
def stack(x):
    return t.stack(list(x))
def trail(a,b):return t.minimum(a,b)

def ab(h,u):
 A=dot(h.diff(dim=1),.5*(u[:,1:]+u[:,:-1])).sum(1)
 B=dot(u.diff(dim=1),.5*(h[:,1:]+h[:,:-1])).sum(1)
 return A,B
def compare(h,u,scale0,dates,j,delta,ix):
 x=h[j];r=u[j]
 A,B0=ab(x,r)
 a,b=ab(x[:,[0,-1]],r[:,[0,-1]])
 D=a+b
 assert (D-A-B0).abs().max()<1e-7
 # Move RMS gain into the head as a labeled alternative.
 g=scale0[j][:,:,None]
 C,E=ab(x/g,r*g)
 c,e=ab(x[:,[0,-1]]/g[:,[0,-1]],(r*g)[:,[0,-1]])
 assert (D-C-E).abs().max()<1e-7
 # Matched permutation of the joint increments preserves both endpoints.

 def ordered(z):
  return t.cat([z[:,:1],z[:,:1]+z.diff(dim=1)[ar(len(j))[:,None],ix].cumsum(1)],1)
 F0,G=ab(ordered(x),ordered(r))
 assert (D-F0-G).abs().max()<1e-7
 return join2(D,a,b,A,B0,F0,G,c,e,C,E)
def cal_stats(vals,d,hosts):
 z=vals[:,hosts];D,a,b,A,B0,sh1,sh2,da,db,ca,cb=z.unbind(-1)
 def decision(a,b,A,B,q):
  c=a.abs()-b.abs();f=A.abs()-B.abs()
  good=(D.abs()>q)&(c.abs()>q)
  usable=good&(f.abs()>q)
  flip=usable&(c*f<0)
  displaced=(a-A).abs()>q
  return stack([T(D.numel()),(D.abs()>q).sum(),good.sum(),usable.sum(),flip.sum(),(usable&~flip&displaced).sum(),((a*A<0)&(trail(a.abs(),A.abs())>q)).sum(),((b*B<0)&(trail(b.abs(),B.abs())>q)).sum()])
 c=a.abs()-b.abs();f=A.abs()-B0.abs()
 mask=(c*f<0)&(trail(c.abs(),f.abs())>.02)
 wit=[]
 for group in (mask,(c*f>0)&((a-A).abs()>.02)&(trail(c.abs(),f.abs())>.02)):
  if group.any():
   x,y=(((a-A).abs()*group).flatten().argmax()//len(hosts)),(((a-A).abs()*group).flatten().argmax()%len(hosts))
   wit.append(dict(W=d[x],site=hosts[y],value=z[x,y]))
  else:wit.append(None)
 return dict(sweep=stack([decision(a,b,A,B0,q) for q in (.005,.01,.02,.05)]),reordered=decision(a,b,sh1,sh2,.02),gain=decision(da,db,ca,cb,.02),perSite=mask.sum(0),displaced=quant((a-A).abs().flatten()),witness=wit)
def fixtures():
 # Coordinates [u,h]. One true flip, no flip despite movement, tie, one-factor, overshoot.
 f=T([[[1,1],[3,1],[3,2]],[[1,1],[1,2],[3,2]],[[1,1],[2,2],[3,3]],[[1,1],[1,4],[1,5]],[[1,1],[4,1],[3,2]]])
 u=f[:,:,:1];h=f[:,:,1:]
 a,b=ab(h,u);d,e=ab(h[:,::2],u[:,::2])
 close(stack([a[0],b[0],d[0],e[0]]),T([3,2,2,3]))
 assert a[1]<b[1] and a[2]==b[2] and b[3]==0
 close(ab(h.flip(1),u.flip(1))[0],-a)
 rot=T([[.6,.8],[-.8,.6]])
 hr=nn.pad(h,(0,1))@rot;ur=nn.pad(u,(0,1))@rot
 close(ab(hr,ur)[0],a)
 hr[:,1]=hr[:,1]@rot;ur[:,1]=ur[:,1]@rot
 close(dot(hr,ur),dot(h,u))
 return join2(d,e,a,b,ab(hr,ur)[0])
def run_nx():
 assert req['calendarForecast']
 rows,join=arch()
 tbl=bydate(join);h=tbl['h'].double();d=tbl['date']
 opts=nx_opts();addr=nx_layout()['address']
 heads=[];writers=[];gains=[];errors=[];ring=[];raw=[]
 blocks=t.zeros(len(d),64,2,2,device=dev,dtype=F)
 start=clock()
 positions=[];times=[]
 for i,k in enumerate(req['dates']):
  stepcheck()
  w=model(matrices(k))
  head=w['ff_out.weight'].double().clone()
  gain=w['ln_f.weight'].double().clone()
  assert gain.abs().min()>0
  writers.append(nx_write(w,addr))
  gains.append(gain)
  heads.append(head[opts])
  ring.append(head)
  if i>=2:
   x=h[i-1,:64]
   a=x@ring[0].T;b=x@ring[2].T
   blocks[i-1]=stack([join2(z.logsumexp(-1),dot(z.softmax(-1),b-a)) for z in (a,b)]).transpose(0,1)
   ring.pop(0)
  errors.append((dot(h[i],head[opts[:,0]]-head[opts[:,1]])-tbl['m'][i]).abs())
  del w
  if (i+1)%250==0:
   publish('progress'+str(k),dict(n=T(i+1,I)),dict(dates=i+1,last=k,mae=stack(errors).mean(),seconds=clock()-start))
 U=stack(heads);u=U[:,:,0]-U[:,:,1];gain=stack(gains);writers=stack(writers)
 check=stack(errors)
 assert t.equal(d,T(req['dates'],I))
 publish('fixtures',dict(errors=check,test=fixtures()),dict(maxima=stack([check[:,i:j].amax() for i,j in [(0,32),(32,64),(64,96),(96,120)]]),controls=fixtures(),n=len(d)))
 header=loadpart('calendarForecast')
 unbroken=nn.pad((~visible).long().cumsum(0),(1,0))
 def grid(n):
  j=ar(len(d)-n)[:,None]+ar(n+1)
  a,b=d[j[:,0]],d[j[:,-1]]
  return j[((d[j].diff(dim=1)==20).all(1))&(unbroken[b+1]==unbroken[a])]
 clocktests(tbl,U,blocks,opts,d,grid(2)[:,1],header)
 sweep(h,u,gain,d,grid,publish)
 # True short final interval and public endpoint pairs. No bridge across missing times.
 common=T([1250*i for i in range(24)]+[29042],I)
 public=t.isin(common,d)
 ok=public[1:]&public[:-1]&(unbroken[common[1:]+1]==unbroken[common[:-1]])
 last=ab(h[-2:][None],u[-2:][None])
 publish('support',dict(last=stack(last)),dict(last=d[-2:],public=common[public],connected=ok.sum(),finalValid=(unbroken[d[-1]+1]==unbroken[d[-2]]),lastMed=quant(stack(last).abs().T)[1]))
 # Prospective outcome. Predictions already committed on chronology and unseen token pairs.
 p=header['windows'][:,0]+80;left=t.searchsorted(d,p);right=t.searchsorted(d,p+80)
 assert t.equal(d[right],p+80)
 truth=join2(dot(h[right]-h[left],u[left]),dot(u[right]-u[left],h[left]))
 fc=header['yhat']
 errors=(truth[:,None]-fc).abs()
 def rate(mask):
  signed=truth[:,mask].abs().diff(dim=-1).squeeze(-1)
  vote=fc[:,:,mask].abs().diff(dim=-1).squeeze(-1)
  return dict(n=T(signed.numel()),resolved=(signed.abs()>.02).sum(),mae=errors[:,:,mask].mean((0,2)),wrong=((signed[:,None]*vote<0)&(signed[:,None].abs()>.02)).sum((0,2)),abstained=((vote.abs()<=.02)&(signed[:,None].abs()>.02)).sum((0,2)))
 publish('predictive',dict(y=truth,yhat=fc,dates=p),dict(visits=len(p),held=rate(header['held']),later=rate(~header['held'])))
 # Compare full sampled chord with the paths and the fixed-direction amplitude control.
 sk=join('sk');q=join('path');n=t.searchsorted(d,sk)
 g=grid(1);g=g[t.isin(g[:,1],n)]
 p=subset_day(d[g[:,1]],sk,q)
 a=tbl['amp'];i=g[:,0];j=g[:,1]
 chord=norm(scale(writers[j,None],a[j])-scale(writers[i,None],a[i]))
 gap=p[:,0]-chord
 phase=d[i]*3//29053
 sel=slice(512)
 valid=(p[:,0]>1e-8)
 ratio=div(chord,p[:,0])
 summary=[]
 for stage in range(3):
  m=phase==stage
  summary.append(stack([quant(y[m,:,:512].flatten(0,2)) for y in [p[:,0],chord,gap,ratio,p[:,0]-p[:,1]]]))
 # Quiet entry, matched active and non-return arm on consecutive windows.
 entry=norm(writers[i])*a[i,0].abs()
 q0=entry<=entry[:,:512].quantile(.1,dim=1,keepdim=True)
 turn=norm(unit(writers[j])-unit(writers[i]))
 high=turn>=turn[:,:512].quantile(.9,dim=1,keepdim=True)
 back=(norm(writers[j])*a[j,0].abs())>=entry[:,:512].median(1,True).values
 quiet=stack([stack([v[:,:512].sum(),(v&back)[:,:512].sum()]) for v in (q0&high,q0&~high,~q0&high,~q0&~high)])
 # Give an ordinary high-excess case and a within-window matching control per block.
 ii=(p[:,0,0,:512].reshape(len(i),16,32))
 cc=chord[:,0,:512].view_as(ii)
 ee=entry[:,:512].view_as(ii)
 pick=(ii-cc).argmax(-1)
 def one(x):return x.gather(2,pick[...,None])
 cost=((ii+1e-10)/(one(ii)+1e-10)).log().abs()+((ee+1e-10)/(one(ee)+1e-10)).log().abs()
 cost=cost.masked_fill((ii-cc)>=one(ii-cc),t.inf)
 best=cost.amin(2)
 publish('travel',dict(W=d[i],chord=chord.float(),quiet=q0,turn=turn.float(),match=cost.argmin(2).short(),nominee=pick.short()),
   dict(windows=len(i),valid=valid[:,:,:512].sum(),minGap=gap.amin(),bad=(gap< -1e-5*(1+chord)).sum(),stages=stack(summary),matched=(best<.2).sum(),groups=best.numel(),quiet=quiet,focus=quant(ratio[:,:,512:])))


def sweep(h,u,gain,d,grid,publish):
 for dur in [40,80,240]:
  j=grid(dur//20)
  primary=(d[j[:,0]]%dur)==0
  order=t.rand(len(j),j.shape[1]-1,device=dev,generator=rng(319+dur)).argsort(1)
  z=cat([compare(h,u,gain,d,j0,dur,i0) for j0,i0 in zip(j.split(60),order.split(60))])
  scopes=[cal_stats(z[primary],d[j[primary,0]],ar(120)[x:y]) for x,y in ((0,32),(32,64),(64,96),(96,120))]
  report0=cal_stats(z,d[j[:,0]],ar(120))
  blocks0=[]
  for g in range(3):
   keep=primary&(d[j[:,0]]*3//29053==g)
   blocks0.append(cal_stats(z[keep],d[j[keep,0]],ar(120))['sweep'][2])
  publish('grid'+str(dur),dict(days=d[j[primary,0]],values=z[primary],allDays=d[j[:,0]],gaps=join2(z[...,1].abs()-z[...,2].abs(),z[...,3].abs()-z[...,4].abs()).float()),dict(windows=primary.sum(),allPhases=len(j),strata=scopes,stage=stack(blocks0),pooled={k:v for k,v in report0.items() if k!='perSite'}))


def from_tensors(path):
    import json
    from pathlib import Path
    data = t.load(path, map_location=dev, weights_only=True)
    h, u, gain = (data[key].double() for key in ("h", "u", "gain"))
    d, visible = data["dates"].long(), data["visible"].bool()
    assert h.shape == u.shape == (len(d), 120, 384)
    assert gain.shape == (len(d), 384) and gain.abs().min() > 0
    assert visible.shape == (29053,) and (d.diff() > 0).all() and visible[d].all()
    fixtures()
    unbroken = nn.pad((~visible).long().cumsum(0), (1, 0))

    def grid(n):
        j = ar(len(d)-n)[:, None] + ar(n+1)
        a, b = d[j[:, 0]], d[j[:, -1]]
        return j[((d[j].diff(dim=1) == 20).all(1)) & (unbroken[b+1] == unbroken[a])]

    def publish(name, tensors, stats):
        t.save(tensors, name + ".pt")
        Path(name + ".json").write_text(json.dumps(stats, default=lambda x: x.tolist(), allow_nan=False))

    sweep(h, u, gain, d, grid, publish)


if __name__ == "__main__":
    import sys
    cat = t.cat
    from_tensors(sys.argv[1])
