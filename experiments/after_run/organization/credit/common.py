# Discovery metadata and physical conventions.
def nx_opts():
 return cat([short['options'][:64:2],short['options'][64:96],*[join2(dep['core'][q]['target'],dep['core'][q]['foil']) for q in ('copy','natural')]]).long()
def nx_sample():
 r=rng(61982612)
 pick=cat([m[perm(len(m),r)[:32]]+1536*b for b,m in enumerate(members)])
 focus=T([11191,1932,2345,2966,1850,5*1536+1319,5*1536+1338,24407],I)
 assert eligible[focus].all() and eligible[pick].all()
 return cat([pick,focus])
def nx_write(w,ix):
 return cat([w[keys(b)[1]].T for b in range(16)])[ix].double()
def nx_layout():
 return loadpart('layout')

def arch():
 rows=[loadpart('scan'+str(i)) for i in range(8)]
 def join(k):return cat([row[k] for row in rows if k in row])
 assert t.equal(join('date'),saves)
 return rows,join
def subset_day(k,d,y):
 i=t.searchsorted(d,k.contiguous())
 assert t.equal(d[i],k)
 return y[i]
def rhead(w,opts):
 return w['ff_out.weight'][opts].double()
def packs(days,tbl):
 return {k:subset_day(days,tbl['date'],tbl[k]).double() for k in ('h','s','m','amp')}
def middle(layout,kind):
 a=layout['audit'].tolist()
 if kind=='nested':return [(i+j,40) for i in a for j in (0,40)]
 return [(i,80) for i in a]+[(i,240) for i in layout['large'].tolist()]
def parts(D,lo,hi,tol=.02):
 # Positive category for representation or product. Unresolved includes weak net.
 return ((lo>tol).long()-(hi< -tol).long())*(D.abs()>tol).long()*D.sign().long()
def bridge(x,y,R,L):
 # Intersect balls about endpoints using the exact convex combination identity.
 delta=y-x
 q=dot(delta,delta)
 h=((q+R.square()-L.square())/(2*q.clamp_min(1e-60))).clamp(0,1)
 return x+scale(delta,h), ((1-h)*R.square()+h*L.square()-h*(1-h)*q).clamp_min(0).sqrt()
def lead(a,b):return t.maximum(a,b)
def trail(a,b):return t.minimum(a,b)
def stepsum(e):
 l=e.cumsum(0)
 return nn.pad(l,(0,0,1,0)),nn.pad(e.flip(0).cumsum(0).flip(0),(0,0,0,1))
def writer_bounds(a,left,right,r,e):
 # a is [dates, two contrasts, addresses]. All distances use FP64.
 r=r.double();e=e.double()
 b=a[0];c=a[-1]
 d=scale(right,c)-scale(left,b)
 dn=norm(d)
 da=a.diff(dim=0)
 weights=nn.pad(da,(0,0,0,0,1,0))+nn.pad(da,(0,0,0,0,0,1))
 h=norm(right-left)
 lr,rr=stepsum(e)
 # Norm uncertainty. For masked save grids this padding exceeds FP64 contraction error.
 floor=(r.amax(0)+e.sum(0))*1e-6+1e-13
 def proj(r0,l,u,side):
  k=ar(len(r))[:,None]
  lower=lead((r-r0).abs(),(h-u).clamp_min(0))
  upper=trail(l,trail(r+r0,h+u))
  lower=t.where(k==side,l,lower)
  assert ((lower-upper)<=10*floor).all()
  base=r.square()+r0.square()
  return (base-upper.square())/2,(base-lower.square())/2
 l0,l1=proj(r[0],lr,rr,1)
 r0,r1=proj(r[-1],rr,lr,len(r)-2)
 def apply(lo,hi,z):
  aa=lo[:,None]*z;bb=hi[:,None]*z
  return trail(aa,bb),lead(aa,bb)
 p,u=apply(l0,l1,-b);v,w=apply(r0,r1,c)
 # Tighten with a ball around each interpolated writer.
 z,R=bridge(left,right,lr,rr)
 center=(z[:,None]*d).sum(-1)
 spread=R[:,None]*dn
 low=lead(p+v,center-spread)
 high=trail(u+w,center+spread)
 extra=(b.abs()+c.abs())*floor*(r.amax(0)+e.sum(0))*12+1e-20
 low=low-extra;high=high+extra
 assert (low<=high).all()
 wl=low*weights;wu=high*weights
 den=dn.square()
 lo=trail(wl,wu).sum(0)-den
 hi=lead(wl,wu).sum(0)-den
 direct=dot(scale(left+right,c-b),d)-den
 floor=.1*t.nanmedian(dn[:,:512].masked_fill(dn[:,:512]==0,t.nan),dim=1).values
 return join2(direct,lo,hi,den,floor[:,None].expand_as(dn))
def polar(a,d0,d1,r,e):
 # Convert length+chord to angular chord. Use a consistent physical orientation.
 assert (r>0).all()
 diff=(e.square()-r.diff(dim=0).square())/(r[1:]*r[:-1])
 assert diff.min()>-1e-6
 return a*r[:,None],unit(d0),unit(d1),t.ones_like(r),diff.clamp_min(0).sqrt()
def wbounds(a,d0,d1,r,e):
 return stack([writer_bounds(*arg) for arg in [(a,d0,d1,r,e),polar(a,d0,d1,r,e)]])
def reader_bounds(h,m,p0,p1,steps,opts):
 # Returns D, J_direct, interval, and radius diagnostics over all interior terms.
 u0=p0[:,0]-p0[:,1];u1=p1[:,0]-p1[:,1]
 D=dot(u1,h[-1])-dot(u0,h[0]);J=dot(u0,h[-1])-dot(u1,h[0])
 coeff=h[2:]-h[:-2];H=h[1:-1];M=m[1:-1]
 fixed=dot(u0,h[1])-dot(u1,h[-2])
 s,tau=stepsum(steps*(1+1e-6)+1e-11)
 def radius(j):
  L=s[1:-1,j,None]*math.sqrt(2);U=tau[1:-1,j,None]*math.sqrt(2)
  z,R=bridge(u0,u1,L,U)
  return z,R
 z,R=radius(2);_,Rfull=radius(0)
 # Use all available sites sharing each oriented pair, with sign alignment.
 same=(opts[:,None]==opts[None]).all(-1).double()-(opts[:,None]==opts.flip(-1)[None]).all(-1).double()
 gram=(H@H.mT)*same.abs()
 rhs=(coeff@H.mT)*same.abs()
 q=t.linalg.solve(gram+eye(len(opts))*1e-7,rhs.mT).mT
 residual=coeff-q@H
 score=(q*same)@M[...,None]
 estimate=score.squeeze(-1)+dot(residual,z)
 err=q.abs().sum(-1)*.004+norm(residual)*R
 def reduce(a,b):
  return t.maximum(a[0],b[0]),t.minimum(a[1],b[1])
 lo,hi=estimate-err,estimate+err
 # Additional outward numerical screens from endpoints and the global max coordinate.
 for c,r in [(u0,s),(u1,tau)]:
  residual0=dot(residual,c)+score.squeeze(-1)
  box=residual.abs().sum(-1)*2*r[1:-1,1,None]+q.abs().sum(-1)*.004
  lo,hi=reduce((lo,hi),(residual0-box,residual0+box))
 z0=dot(coeff,z);w0=norm(coeff)*R
 lo,hi=reduce((lo,hi),(z0-w0,z0+w0))
 lo=lo-1e-7;hi=hi+1e-7
 # NX08. A retrospective measurement of u_i dot c_i would remove this
 # term. Compare with acquisition at the middle and a first-visit buffer.
 mid=len(lo)//2
 return join2(D,J,fixed+lo.sum(0),fixed+hi.sum(0),2*w0.sum(0),2*(norm(coeff)*Rfull).sum(0),norm(residual).sum(0)/norm(coeff).sum(0).clamp_min(1e-14),(hi-lo).amax(0),(hi-lo).sum(0)-(hi-lo).amax(0),(hi-lo).sum(0)-(hi-lo)[mid],(hi-lo).sum(0)-(hi-lo)[0],2*.004*q.abs().sum((0,2)))
def bydate(join):
 return {k:join(k) for k in ('h','s','m','amp','date')}
def run_bounds(layout,join,kind):
 ch=loadpart('lengths')
 opts=nx_opts();addr=layout['address']
 tbl=bydate(join)
 days=join('bk');budget=join('budget')
 heads={};writers={}
 for k in req['dates']:
  stepcheck()
  w=model(matrices(k))
  heads[k]=rhead(w,opts);writers[k]=nx_write(w,addr)
  del w
 results=[];wres=[];windows=[];ex=[];chords=[]
 for start,length in middle(layout,kind):
  stop=start+length;step=T(range(start,stop+1,20),I)
  x=packs(step,tbl)
  lens=subset_day(step,ch['days'],ch['length'])
  rr=wbounds(x['amp'],writers[start],writers[stop],lens[:,:,0],lens[1:,:,1])
  wres.append(rr)
  distance=norm(writers[start]-writers[stop])
  ex.append(exterior(x['amp'],lens[:,:,0],lens[1:,:,1],distance))
  chords.append(distance)
  motion=subset_day(T(range(start+1,stop+1),I),days,budget).view(-1,20,4).sum(1)
  results.append(reader_bounds(x['h'],x['m'],heads[start],heads[stop],motion,opts))
  windows.append([start,stop])
 return dict(w=T(windows,I),reader=stack(results),writer=stack(wres),outer=stack(ex),distance=stack(chords))
def bounds_report(data):
 r=data['reader'];w=data['writer'][:,:,:,:512]
 def count(d,a,b):
  q=freq(a==b);return stack([(a!=0).sum(),(b!=0).sum(),((a*b)<0).sum(),((a*b)>0).sum()])
 D,J,lo,hi=r[...,:4].unbind(-1)
 top=parts(D,J,J);bottom=parts(D,lo,hi)
 val=[]
 for m in w.unbind(1):
  v,l,h,den,f=m.unbind(-1)
  yes=den>f.square()
  val.append(count(den,parts(t.ones_like(v),v/den,v/den,.1)*yes,parts(t.ones_like(v),l/den,h/den,.1)*yes))
 ext={}
 if 'outer' in data:
  x=data['outer'][:,:,:512]
  sign=x[...,6]*x[...,7]
  ext.update(limit=stack([(sign<0).sum((0,2)),(sign>0).sum((0,2)),(sign==0).sum((0,2))]))
 return dict(**ext,windows=len(w),reader=count(D,top,bottom),width=quant((hi-lo).flatten()),empty=(hi<lo).sum(),writers=stack(val),round='empirical screen only')

def calwindows(vis,grid):
 dates=ar(len(vis)-160)
 ok=(dates%240==0)&grid.unfold(0,161,1)[:,::20].all(1)&vis.unfold(0,161,1).all(1)
 k=dates[ok&((dates+160<=12600)|(dates>=16800))]
 return join2(k,(k+160<=12600).long())
def choose_early(join):
 flags=t.zeros_like(visible);flags[saves]=True
 windows=calwindows(visible,flags)
 # Suppress already exposed held destinations.
 layout=nx_layout()
 probes=cat([layout['audit'][:,None]+ar(5)*20,(layout['large'][:,None]+ar(13)*20)[:,:5]]).flatten()
 probes=cat([probes,(layout['large'][:,None]+ar(13)*20).flatten()])
 windows=windows[~t.isin(windows[:,0]+160,probes)]
 days=cat([(windows[:,0,None]+ar(5)*20).flatten(),windows[windows[:,1]==1,0]+160]).unique(sorted=True)
 assert not t.isin(windows[windows[:,1]==0,0]+160,days).any()
 table=bydate(join)
 publish('asof',dict(days=days,window=windows,states=subset_day(days,table['date'],table['h'])),dict(days=days,windows=windows))
