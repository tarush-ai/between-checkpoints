"""No weight descriptors. One observation read per state, all six strata together."""
def score_rows(g):
 H=g('H')
 s=g('scores')[:96]
 twins=(H[64:128:2]-H[65:128:2]).abs().max()
 h=cat([H[64:128:2],H[128:160],H[192:248]])
 score=cat([s[:64:2],s[64:96]])
 assert h.shape==(120,384)
 return h,score,cat([score[:,3],targets(g).float(),g('legacy')[-24:]]),twins
def geometry(x,y,r,q,e):
 # Shape [sites,eligible]. Gram factors evaluated without constructing the matrix.
 x=x.double();y=y.double()
 p=(x*x).sum(0);z=(y*y).sum(0);v=(x*y).sum(0)
 lateral=(e.square()-(q-r).square())
 move=((y*q-x*r).square().sum(0)+v*lateral)
 det=((p*z-v*v).clamp_min(0)*lateral.clamp_min(0)*((r+q).square()-e.square()).clamp_min(0)*.25)
 share=.5*(1-(1-4*det/move.square().clamp_min(1e-60)).clamp(0,1).sqrt())
 mag=move.clamp_min(0).sqrt()
 return stack([mag,(y*q-x*r).norm(dim=0),share,(y-x).norm(dim=0),((p*z-v*v).clamp_min(0)/(p*z).clamp_min(1e-60)).sqrt(),(move>1e-18).double(),(move< -1e-12).double()])
def run_nx():
 assert not any(k.startswith('snap') for k in inputs)
 a=nx_layout();ix=a['address'];assert t.equal(ix,nx_sample())
 lookup=t.searchsorted(ids,ix.contiguous())
 sid=lookup[-8:][:4][T([3,1,3,2,0],I)]
 assert t.equal(ids[sid],natural_ids)
 site=ar(64);fit=~held_host[:64];hold=~fit
 split0=hold & (site%2==0);split1=hold & ~split0
 assert split0.any() and split1.any()
 blockids=ids//1536
 def layersum(x):
  return t.zeros((*x.shape[:-1],16),device=dev,dtype=F).index_add_(-1,blockids,x.double())
 stricter=[];budgets=[];quiet=[];onsets=[];days=req['observations'];idx=set(saves.tolist())
 probes=set([9600,14400,22320]+a['audit'][::6].tolist())
 detailed={k+i for k in probes if k in idx and k+20 in idx for i in range(21)}
 months={u+i for u in a['audit'].tolist()+a['large'].tolist() for i in range(81 if u in a['audit'].tolist() else 241)}
 saved=[];dense=[];base=[];lags=[];arms=[];daily=[];training=[];cases=[];snips=[]
 path=t.zeros(2,2,len(ix),device=dev,dtype=F)
 hist=t.zeros(6,7,16,device=dev,dtype=F)
 prev=None;last=None;seen=0;edges=0;warn=[];origin=None;deviation=[];curves=[]
 for n,k in enumerate(days):
  if n%100==0:stepcheck()
  g=cleanobs(k)
  if last!=k-1:
   prev=None;old=None;origin=None;path.zero_();prior_move=None
  h,s,m,err=score_rows(g)
  # Only the two true lexical duplicates are checked as equivalent prefixes.
  deviation.append(err)
  D=g('D')[:96].flatten(1)[:,ids]
  panels=[g('N').flatten(1)[:,ids],D[:64],D[64:],g('key').flatten(1)[:,ids],g('evidence').reshape(16,-1)[:,ids],g('C').flatten(1)[:,ids]]
  amp=stack([panels[0][0,lookup],panels[0][0,lookup]-panels[0][1,lookup]]).double()
  lp=g('natural').double()
  logp,tv=g('natural_edit').double().unbind(2)
  succ=lp.exp()-logp.exp()
  rem=tv-succ.abs()
  delta=lp-logp
  split=(delta[:,split0].mean(1)-delta[:,split1].mean(1)).abs()
  read=join2(succ,tv-succ.clamp_min(0),tv-(-succ).clamp_min(0))
  if last==k-1:
   edges+=1
   r=g('theta')[2].flatten()[ids].double()
   step=g('movement')[2].flatten()[ids].double()
   diag=g('T512').clone()[:256].view(F)
   total=diag[14]
   left2=(total.square()-g('movement').view(3,-1)[:,ids].double().square().sum()*(1-3e-7)).clamp_min(0)
   budget=join2(total,diag[30],left2.sqrt(),diag[6])
   budgets.append(join2(T(k),*budget))
   E=g('E').view(2,48,-1)[:,:,ids].double()
   S=g('A2').view(2,-1)[:,ids].double()*98304
   unsigned=E.abs().sum(1);sgn=E.sum(1)
   low=t.where(S>1e-18,unsigned.square()/S,0.).sum(0)
   cross=1-sgn.sum(0).abs()/unsigned.sum(0).clamp_min(1e-30)
   energy=S.sum(0);mag=unsigned.sum(0)
   bad=((S<=1e-18)&(unsigned>1e-9)).sum()
   prior=join2(step,energy,mag,low,cross,sgn.abs().sum(0)/mag.clamp_min(1e-30),g('grad')[2].flatten()[ids].double())
   if prev is not None:
    x,y,ra,e,u,bud,k0,ac,ad,cut,ph=prev
    assert k0==k-1
    q=r
    floor=3e-7*(ra+q+e)
    violation=(q-ra).abs()>e+floor
    angle=(e.square()-(ra-q).square()).clamp_min(0).sqrt()/((ra*q).sqrt().clamp_min(1e-30))
    z=stack([geometry(f,l,ra,q,e) for f,l in zip(x,y)])
    hist.add_(layersum(z))
    f=geometry(x[0][fit][:,sid],y[0][fit][:,sid],ra[sid],q[sid],e[sid])
    arms.append(join2(f[2],f[3],angle[sid],f[4],cut,ad[:,fit].abs().mean(1),f[0],f[5]))
    seen+=1
    warn.append(stack([violation.sum(),bad,(ra<=0).sum(),(z[:,5]==0).sum()]))
    # Paired extremes and layer-specific continuous screening, no causal reading.
    signed=(y[0].double()-x[0].double()).mean(0)
    groups=stack([u[:,1],u[:,2],u[:,3],u[:,4],angle,(q-ra).abs(),z[0,0],z[0,2],signed,u[:,6]])
    # Same time and block. Aligned on unsigned E, previous step, and energy octaves.
    prior0=ph if ph is not None else e*0
    bins=(blockids*32+u[:,2].clamp_min(1e-19).log2().floor().long().clamp(-31,0)+31)*32+u[:,1].clamp_min(1e-20).log2().floor().long().clamp(-16,15)+16
    ix0=(bins*8+prior0.clamp_min(1e-30).log2().floor().long().clamp(-17,-10)+17).argsort()
    # Greedy disjoint pairs sorted secondarily by address. Require identical strata.
    l=ix0[::2][:len(ids)//2];v=ix0[1::2]
    mask=(bins[l]==bins[v])&((prior0[l]+1e-12)/(prior0[v]+1e-12)).log().abs().lt(.7)&(u[l,4]-u[v,4]).abs().gt(.25)
    sign=(u[l,4]-u[v,4]).sign()*mask
    # Follow-up after the startup energy imbalance. Retain original comparisons too.
    def tight(f):
     return ((f[l]+1e-24)/(f[v]+1e-24)).log().abs()<.10
    ms=mask&tight(u[:,1])&tight(u[:,2])&tight(prior0)
    stricter.append(cat([((groups[:,l]-groups[:,v])*sign*ms).sum(1),ms.sum().view(1)]))
    quiet.append(stack([(u[:,1]<=u[:,1].median())&(u[:,3]>=u[:,3].median()),u[:,1]<=1e-18, (u[:,3]>1e-16)&(u[:,1]>1e-18)]).sum(1))
    training.append(cat([groups.mean(1),((groups[:,l]-groups[:,v])*sign).sum(1),stack([mask.sum(),bud[3],(u[:,1]<1e-18).sum(),u[:,5].mean()])]))
    lags.append(T(k0,I))
    # Chord-path comparisons end on the previous state as the current packet supplies its norm.
    r0=ra[lookup];r1=q[lookup];ds=e[lookup];a0=ac[0];a1=ac[1]
    fixed=(a1*r1-a0*r0).abs()
    vv=fixed.square()+a0*a1*(ds.square()-(r1-r0).square())
    path+=stack([vv.clamp_min(0).sqrt(),fixed])
    if k0 in idx:
     onsets.append(stack([ra[lookup],e[lookup],u[lookup,3],u[lookup,4],u[lookup,1],angle[lookup]]).float())
     snips.append((k0,path.clone(),r1))
     path.zero_()
   ac=stack([old[1],amp])
   prev=(old[0],panels,r,step,prior,budget,k,ac,delta,split,prior_move)
   prior_move=step
   if k in detailed:
    dense.append((k,h[:64].clone(),s.clone(),r[lookup],step[lookup],amp,budget))
   if k in months:base.append((k,budget))
  if k in idx:
   saved.append((k,h.clone(),s.clone(),m.clone(),amp))
  if k%20==0:
   if origin is not None and k==origin+20 and len(buf)==20:
    p=stack(buf+[read]);minimum=t.minimum(p[...,1],p[...,2])
    b0=p[0,:,:,0]
    dx=(p[:,:,:,0]-b0).abs().amax(0)
    ux=(minimum-minimum[0]).abs().amax(0)
    gap=(minimum[-1]-minimum[0]).abs()
    swing=(p[1:]-p[:-1]).abs().sum(-1)*.5
    cases.append(stack([((dx<1e-5)&(ux>.001)).sum(1),((ux>.001)&(gap<=.001)).sum(1),(ux>.001).sum(1),ux.mean(1),swing.amax(0).mean(1),dx.mean(1)]))
   origin=k;buf=[]
  if origin is not None:buf.append(read)
  daily.append(stack([tv.mean(1),rem.mean(1),succ.abs().mean(1),rem.min(1).values,(rem< -1e-5).sum(1)]))
  old=(panels,amp)
  last=k
  if (n+1)%1200==0:
   publish('progress'+str(k),dict(count=T(n+1,I)),dict(day=k,states=n+1,triples=seen,second=hist[0,2].sum()/hist[0,5].sum(),triangle=stack(warn).sum(0)))
 assert len(lags)==seen and edges==len(days)-len(req['segments'])
 table=dict(keys=stack(lags),function=stack(arms).float(),training=stack(training).float(),hist=hist)
 def distribute(rows,names):
  if rows:
   table[names[0]]=T([q[0] for q in rows],I)
   for f,col in enumerate(names[1:],1):table[col]=stack([q[f] for q in rows])
 distribute(saved,['date','h','s','m','amp'])
 distribute(base,['bk','budget'])
 distribute(dense,['dk','dh','ds','r','step','da','db'])
 distribute(snips,['sk','path','radius'])
 z=stack(training);a0=stack(daily);c0=stack(cases)
 table.update(tight=stack(stricter),quiet=stack(quiet),budgets=stack(budgets),point=stack(onsets))
 table['complement']=c0
 table['daily']=a0.float()
 publish(mode,table,dict(tight=stack(stricter).sum(0),states=len(days),spans=len(req['segments']),edges=edges,usable=seen,saves=len(saved),windows=len(cases),twins=stack(deviation).max(),flags=stack(warn).sum(0),blocks=allowed.sum(1),second=hist[:,2].sum(1)/hist[:,5].sum(1),path=hist[:,0].sum(1),scalar=hist[:,1].sum(1),medians=quant(z[:,:10])[1],matches=z[:,20].sum(),diff=z[:,10:20].sum(0)/z[:,20].sum().clamp_min(1),clipped=(z[:,21]<.99999).sum(),redistribution=a0.mean(0),excursions=c0.sum(0),bytes=sum(inputs['obs'+str(k)][1]['size'] for k in days),seconds=clock()-begin))
