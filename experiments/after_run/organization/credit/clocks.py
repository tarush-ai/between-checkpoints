"""Shared-clock witnesses on the identical prompt and scoring site."""
def intervals(y,x,z,eps):
 q=z-x
 ok=q.abs()>1e-12
 a=(y-x-eps)/t.where(ok,q,1)
 b=(y-x+eps)/t.where(ok,q,1)
 # Singletons satisfy all clocks or none.
 feasible=(x-y).abs()<=eps
 l=t.where(ok,trail(a,b),t.where(feasible,-t.inf,t.inf))
 u=t.where(ok,lead(a,b),t.where(feasible,t.inf,-t.inf))
 return l,u
def conflicts(l,u,opts):
 # Index [window,host]. Compare intervals within the same physical row or pair.
 same=(opts[:,None]==opts[None]).all(-1)
 lo=lead(l,T(0));hi=trail(u,T(1))
 valid=lo<=hi
 opposite=(lo[:,:,None]>hi[:,None,:])&valid[:,:,None]&valid[:,None,:]&same
 alone=((lo[:,:,None]>hi[:,None,:])&same).any(2)
 line=((l[:,:,None]>u[:,None,:])&same).any(2)
 # Shared timing can fail even in groups where all sites individually fit.
 good=(~valid[:,None,:]&same).any(2)
 bona=opposite&~good[:,:,None]
 return opposite,bona,stack([(~valid).sum(),(valid&alone).sum(),bona.any(2).sum(),line.sum(),valid.sum()])
def clocktests(table,U,part,opts,days,grid,header):
 k=days[grid];H=table['h'][grid].double();m=table['m'][grid].double()
 u0,u1=U[grid-1],U[grid+1]
 raw0=dot(H[:,:,None],u0);raw1=dot(H[:,:,None],u1)
 p=raw0[...,0]-raw0[...,1];z=raw1[...,0]-raw1[...,1]
 opt,ori=opts.sort(1).values,t.where(opts[:,0]<opts[:,1],1.,-1.)
 l,h=intervals(m,p,z,.004)
 opposite,bona,counts=conflicts(l,h,opt)
 raw=table['s'][grid,:,:2].double()
 r,s=intervals(raw,raw0[:,:64],raw1[:,:64],.002)
 same,best,stats=conflicts(r.flatten(1),s.flatten(1),opts[:64].reshape(-1,1))
 different=~(opt[:64,None]==opt[None,:64]).all(-1)
 rawConflict=best&different.repeat_interleave(2,0).repeat_interleave(2,1)
 pairpass=(lead(r.amax(-1),T(0))<=trail(s.amin(-1),T(1)))
 # A common full-head interpolation is stronger. Permit any fraction consistent
 # with both raw logits on this site. Check per-site convex envelope and tangents.
 L=lead(r.amax(-1),T(0));R=trail(s.amin(-1),T(1))
 P=part[grid]
 z0,z1=P[:,:,0,0],P[:,:,1,0]
 sl=P[:,:,0,1]
 sr=P[:,:,1,1]
 # sl=E_left[(right-left) h], sr=E_right[(right-left) h].
 top=z0+lead((z1-z0)*L,(z1-z0)*R)
 bot=lead(z0+trail(sl*L,sl*R),z1+trail(sr*(L-1),sr*(R-1)))
 obs=table['s'][grid,:,2].double()
 rejects=((obs>top+.004)|(obs<bot-.004))&pairpass
 # Counterexamples to constant speed versus any clock, plus one- and two-row cases.
 witnesses=[]
 def explain(mask,name):
  if mask.any():
   ii,a,b=[int(u) for u in t.nonzero(mask)[0]]
   witnesses.append(dict(W=k[ii],scope=name,rows=[a,b],options=opts[[a,b]],observed=m[ii,[a,b]],left=p[ii,[a,b]],right=z[ii,[a,b]],low=l[ii,[a,b]],high=h[ii,[a,b]]))
 explain(bona,'pairAllIndividuallyPossible')
 explain(opposite,'twoSites')
 if rawConflict.any():
  x,i,j=t.nonzero(rawConflict)[0].tolist()
  witnesses.append(dict(W=k[x],scope='sameTokenDistinctPairs',indices=[i,j],token=opts.flatten()[i],observed=raw[x].flatten()[[i,j]],left=raw0[x].flatten()[[i,j]],right=raw1[x].flatten()[[i,j]]))
 if rejects.any():
  x,i=t.nonzero(rejects)[0].tolist()
  witnesses.append(dict(W=k[x],scope='fullHead',site=i,interval=stack([L[x,i],R[x,i]]),partition=obs[x,i],lower=bot[x,i],upper=top[x,i]))
 # Planted linear, constant, time warped, sign reversal and rounding floor.
 checks=[]
 for x,y,λ in [(p,z,.5),(p,p,.5),(p,z,.24),(z,p,.84),(p,z,.0)]:
  lo,hi=intervals(x+(y-x)*λ+.003999,x,y,.004)
  checks.append(((lo>λ)|(hi<λ)).sum())
 assert not stack(checks).any()
 # NX05 uses only the earliest held middle date per forecast.
 valid=k[:,None]==(header['windows'][:,0]+100)[None]
 a,b=t.where(valid)
 predictions=[]
 if len(a):
  pairs=t.triu((opt[:,None]==opt[None]).all(-1),diagonal=1)
  i,j=t.where(pairs)
  if len(i):
   cues=header['exposure'][b]*ori[None,:,None]
   prior=(cues[:,i]-cues[:,j]).abs()
   scores=t.cat([prior,t.rand(len(a),len(i),1,device=dev,generator=rng(701))],2)
   for subset in [t.ones_like(i,dtype=t.bool),header['held'][i]]:
    if subset.any():
     chosen=scores[:,subset].argmax(1)
     hit=(opposite|opposite.mT)[a][:,i[subset],j[subset]]
     predictions.append(dict(sites=subset.sum(),n=len(hit),rate=freq(hit),hits=hit.gather(1,chosen).sum(0)))
 publish('clocks',dict(W=k,L=l,U=h,rawLow=r,rawHigh=s,partitionPossible=pairpass,rejected=rejects),
    dict(n=len(k),pairs=counts,linear=((p+z-2*m).abs()>.008).sum(),raw=stats,distinct=rawConflict.sum(),
    validBoth=pairpass.sum(),partition=rejects.sum(),common=(lead(r.flatten(1).amax(1),T(0))<=trail(s.flatten(1).amin(1),T(1))).sum(),
    planted=stack(checks),witnesses=witnesses,byPanel=stack([stack([((l[:,a:b]>1)|(h[:,a:b]<0)|(l[:,a:b]>h[:,a:b])).sum(),opposite[:,a:b].any(2).sum()]) for a,b in [(0,32),(32,64),(64,96),(96,120)]]),early=predictions))
