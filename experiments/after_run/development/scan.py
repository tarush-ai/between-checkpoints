pilot=req['mode']=='qualify'
token_lock()
pad=t.stack([t.nn.functional.pad(t.where(ids//1536==i)[0],(0,1536-int(eligible[i].sum())),value=M) for i in range(16)])
def layer(x):
    return t.nn.functional.pad(x,(0,1))[:,pad].sum(-1)
def poles(x,v):
    hi=x.argmax(0);lo=x.argmin(0)
    order=x.argsort(dim=0,stable=True)
    acc=v[order].cumsum(0)
    ix=t.stack([(acc<z).sum(0).clamp_max(len(x)-1) for z in [.05,.5,.95]])
    q=order.gather(0,ix)
    pos=x>0;neg=x<0
    a=t.stack((v@x,v@x.abs(),v@x.square()))
    j=t.stack([lo,hi,*q,pos.sum(0),neg.sum(0)]).byte()
    return a,j
def change(x,y):
    d=y-x
    q=w@d.square();delta=w@d
    result=[q,delta.square(),(w[:,None]*d.square()).amax(0)]
    for group in (ar(64)//8,ar(64)%8):
        z=(ar(8)[:,None]==group).double()*w
        mu=z@d/z.sum(1,keepdim=True)
        between=z.sum(1)@(mu-delta).square()
        within=w@(d-mu[group]).square()
        close(q,delta.square()+between+within)
        result.extend([between,within])
    for i in (0,1):
        v=w[i::2]/w[i::2].sum();u=w[1-i::2]/w[1-i::2].sum()
        xx=x[i::2];yy=y[i::2];mx=v@xx;my=v@yy
        b=x[1-i::2]-mx;c=y[1-i::2]-my
        var=v@(xx-mx).square()
        beta=div(v@((xx-mx)*(yy-my)),var)
        valid=var>1e-20+1e-12*(v@xx.square())
        result.extend([valid.double(),*[t.where(valid,u@res.square(),0.) for res in
          (d[1-i::2],c-b,c-b*beta,c-b*beta.clamp_min(0),c-b*((beta+1)*.5))]])
    return layer(t.stack(result))
def held(v):
    # train/test are matched whole hosts or assignment-balanced domains
    x,y=v
    scores=t.nn.functional.pad(x.abs().float(),(0,1),value=-1)[:,pad]
    rank=scores.argsort(dim=-1,descending=True,stable=True)[:,:,:33]
    u=pad.expand(len(x),-1,-1).gather(-1,rank)
    a=x[:,pad].gather(-1,rank) if False else x.gather(1,u.flatten(1)).view_as(u)
    b=y.gather(1,u.flatten(1)).view_as(u)
    def part(n):
        f=a[:,:,:n];z=b[:,:,:n]
        return t.stack((f.abs().mean(2),(f.sign()*z).mean(2),(f*z>0).double().mean(2),a[:,:,n-1].abs()-a[:,:,n].abs()))
    return t.stack([part(n) for n in (8,16,32)]),u[:,:,:16],a[:,:,:16].sign()
def assays(k,get,p):
    n,l,b,c,key,e=p
    d=tasks(p)[:5]
    h=t.stack([t.stack([v[::2].mean(0),v[1::2].mean(0)]) for v in d],1)
    vals=[h]
    for z in (key,b,b-key):
        a=(gs[:,None]*z).reshape(2,16,M).mean(1)
        vals.extend([a[:,None],a.flip(0)[:,None]])
    hv,ro,sg=held(t.cat(vals,1))
    joint=t.stack([n[:,edit].T,get('natural').double()[None].expand(5,-1)-get('natural_edit')[:,:,0].double(),get('natural_edit')[:,:,1].double()])
    edges=get('Bedge').double().reshape(32,192,2)
    bpos=(edges[:,:,0]-edges[:,:,1])*ss[:,None]
    m=get('legacy')[-24:].double()
    score=get('scores')[:96,3].double()
    # Preserve distinct pair trajectories for role contrasts.
    roles=t.cat([*d,key[::2]-key[1::2],b[::2]-b[1::2],e[::2]-e[1::2]])
    rates=layer(roles.square())/eligible.sum(1)
    return dict(held=hv,role=rates,natural=joint,route=bpos.mean(0),
      margins=t.cat([score[:64:2],score[64:]*gs,m[:12]-m[12:]])),(ro[:4],sg[:4])
def validate_raw(buf,k,p,a,index):
    for i,(field,offset) in enumerate([('N',0),('D',0),('D',64),('C',0),('key',0),('evidence',0)]):
        base=wire['update' if k else 'zero'][field]['offset']+4*U*offset
        y=t.frombuffer(buf,dtype=t.float32,offset=base,count=U*sizes[i]).cuda().view(-1,U)[:,ids[::97]].double()
        assert t.equal(y,p[i][:,::97])
        v=weights[i][:,None]
        close(t.stack([(v*z).sum(0) for z in (y,y.abs(),y.square())]),a[i,:,::97])
        j=index[i,:,::97].long()
        assert t.equal(j[0],y.min(0).indices) and t.equal(j[1],y.max(0).indices)
        for q,u in zip((.05,.5,.95),j[2:5]):
            z=y.gather(0,u[None])
            assert (((v*(y<=z)).sum(0)>=q-1e-12)&((v*(y<z)).sum(0)<=q+1e-12)).all()
def seal(prefix,ks,arrays):
    hashes={}
    for name,z in arrays.items():
        y=t.stack(z)
        assert len(y)==len(ks) and y.is_cuda
        v=memoryview(y.contiguous().cpu().numpy()).cast('B')
        hashes[name]=dict(shape=list(y.shape),dtype=str(y.dtype),bytes=len(v),digest=commit(prefix+'-'+name,v))
        del v,y
    record=dict(states=ks,files=hashes,source=[inputs['obs'+str(k)][1]['sha256'] for k in ks],
        lock=req['pins']['lock'],code=sha(req['worker'].encode()),plan=req['plan'])
    commit(prefix+'-seal',json.dumps(record,sort_keys=True).encode())
    return sum(x['bytes'] for x in hashes.values())
def execute(times,label):
    tick('begin '+label)
    start=clock();last=-2;ring={};before=None;cache={};ks=[];total=0;written=0;lagsizes=[0]*4;timing=[];checks=[];old=-1
    sample=[]
    for i,(k,buf) in enumerate(stream(times)):
        st=clock();total+=len(buf)
        if k//128!=old:old=k//128;ref=hot(old)
        if last+1!=k:ring.clear();before=None
        get,p,info=checked(k,buf)
        if pilot or i%128==0:checks.append(source_check(k,get,p,ref[:,:,k%128]))
        a,j=zip(*(poles(x,v) for x,v in zip(p,weights)))
        a=t.stack(a);j=t.stack(j)
        if pilot or i%128==0:validate_raw(buf,k,p,a,j)
        n=p[0]
        sign=t.stack([w@(n>0).double(),w@(n<0).double()])
        row,selection=assays(k,get,p)
        row.update(moments=t.cat([a.flatten(0,1),sign]).float(),host=j)
        lag=t.full((4,19,16),t.nan,dtype=F,device=dev)
        for z,h in enumerate([1,5,20,240]):
            if k-h in ring:
                lag[z]=change(ring[k-h].double(),n);lagsizes[z]+=1
        ring[k]=n.float();ring.pop(k-240,None)
        row['energy']=lag
        other=t.full((10,M),t.nan,dtype=t.float32,device=dev)
        rows=t.full((96,9),t.nan,dtype=F,device=dev)
        counts=t.full((96,8,4),t.nan,dtype=F,device=dev)
        opt=t.full((32,),t.nan,dtype=F,device=dev)
        native_lex=t.full((4,16,2),t.nan,dtype=F,device=dev)
        if info:
            rows,counts,opt,sl,mu,f=native(k,buf,get,info)
            other=t.cat([mu,sl[1],sl[4],sl[5,:2]]).float()
            if before is not None:
                u,sg=before
                means=(f[:,u]*sg).mean(-1)
                hit=rows[:,3,None,None]==pairs
                for arm,v in enumerate((hit.double(),hit.double()*rows[:,0,None,None])):
                    scored=t.einsum('rfv,rfl->flv',v,means)
                    s=div(scored,v.sum(0)[:,None,:])
                    native_lex[:,:,arm]=s[:,:,0]-s[:,:,1]
        row.update(native=other,rows=rows,opportunity=counts,opt=opt,lex=native_lex)
        if pilot:sample.append(t.cat([a.flatten(0,1)[:,::97].flatten(),lag.flatten(),row['margins']]).nan_to_num())
        for name,v in row.items():cache.setdefault(name,[]).append(v)
        before=selection;last=k;ks.append(k)
        if i+1==len(times) or times[i+1]//128!=old:
            written+=seal(label+str(old),ks,cache)
            ks=[];cache={}
            tick('sealed '+str(k)+' '+str(i+1)+' '+str(total)+' '+str(written))
        if pilot:t.cuda.synchronize();timing.append(clock()-st)
    t.cuda.synchronize()
    seconds=clock()-start
    return dict(first=times[0],last=times[-1],states=len(times),bytes=total,output=written,lag=lagsizes,seconds=seconds,
      projection_seconds=T(seconds)*len(vis)/len(times),projected_data_bytes=T(written)*len(vis)/len(times),
      service=dist(T(timing)),maxerr=t.stack(checks).amax(0)),t.stack(sample) if pilot else None
if pilot:
    reports=[]
    one=timescope(31)
    for i,k in enumerate((1,14526,29021)):
        u=int(one[(one-k).abs().argmin()])
        span=list(range(u,u+32))
        a,x=execute(span,'a'+str(i)+'s');b,y=execute(span,'b'+str(i)+'s')
        assert t.equal(x,y)
        reports.extend([a,b])
    reports.append(execute(list(range(14334,14575)),'long')[0])
    reports.append(execute([k for k in (0,2880,2881,3120,3360,3549,3550,29052) if k in visible],'edge')[0])
    save('timing',dict(spans=reports,peak=t.cuda.max_memory_reserved()))
else:
    a,_=execute(vis,'s')
    assert a['bytes']==1298467590880 and a['lag'][0]==25164
    save('scan',dict(scan=a,peak=t.cuda.max_memory_reserved()))
