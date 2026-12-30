import struct
M=len(ids)
slot=(r&1)^((1-((r>>1)&1))*((r>>3)&1))
ss=1-2*slot.double()
panel=t.load(io.BytesIO(raw('short')),weights_only=True,map_location=dev)['X32sites']
assert panel['synthetic']=='O only'
assert t.equal(panel['ids'][128+r,21+4*slot],panel['options'][64+r,gold])
assert t.equal(panel['ids'][64:128:2,:31],panel['ids'][65:128:2,:31])
close(panel['weight'].double().flatten()/panel['weight'].double().sum(),w)
joint=T(meta['arms'],I)
editids=joint[:,0]*1536+joint[:,1]
assert (mask[editids]).all() and t.equal(editids,T([2966,1932,2966,2345,11191],I))
edit=t.searchsorted(ids,editids)
sizes=[64,64,32,32,32,16]
weights=[w]+[t.full((n,),1/n,dtype=F,device=dev) for n in sizes[1:]]
pairs=T([[253,285],[380,432],[281,273],[936,3212]],I)
def document(x):
    n=struct.unpack_from('<I',x)[0]
    assert 0<n<=len(x)-4 and not any(x[4+n:])
    v=json.loads(bytes(x[4:4+n]))
    assert json.dumps(v,sort_keys=True,separators=(',',':')).encode()==x[4:4+n]
    return v,n
def checked(k,buf):
    fields=wire['update' if k else 'zero']
    assert len(buf)==(51394784 if k else 29767904)
    def chunk(n):
        q=fields[n]
        return memoryview(buf)[q['offset']:q['offset']+q['bytes']]
    h,_=document(chunk('header'))
    assert not any(chunk('reserved'))
    use=k and k-1 in visible
    length=0;info=None
    if k:
        info,length=document(chunk('T'))
        assert info['attempt']==info['after']==k and info['before']==k-1 and info['accepted']
        assert info['order']==dict(first_sequence=96*(k-1),count=96,packed_bytes=393216*(k-1))
        assert info['T_l']['cursor']==96*k and info['T_l']['tokens']==196608*k
    else:assert all(not any(chunk(n)) for n in ['T','M','CE','T512','slots'])
    assert h==dict(version=3,schema=meta['schema'],binding=meta['binding'],operator='right-padded-248x37-f32',score='binding-v2',
        native_dtype='bf16' if k else None,mode='P5',present=[True]*5,O=False,roles=['N64-fixed','L64','B32','O32-placeholder','C32','context24'],
        step=k,draw=k,pre=k-1 if k else None,post=k,training=bool(k),T_length=length)
    get,p=decode(k,buf)
    assert t.equal(get('scores')[:64:2],get('scores')[1:64:2])
    assert all(t.isfinite(x).all() for x in p)
    return get,p,info if use else None
def native(k,buf,get,info):
    def typed(n,typ):
        f=wire['update'][n]
        return t.frombuffer(buf,dtype=typ,offset=f['offset'],count=math.prod(f['shape'])).cuda()
    valid=get('M');cnt=valid.sum(1);use=cnt>0
    u=ar(96)
    row,base,word,pair=typed('slots',I).reshape(96,4).T
    loc=(word&4095)-1
    ix=loc.clamp(0,2046)
    expected=(loc+1)|(use.long()<<12)|((u//48)<<13)|(cnt<<14)|(use.long()<<26)|(1<<30)
    assert (word==expected).all() and (base==row*2048).all() and (row==u+96*(k-1)).all()
    assert t.where(use,(loc>=0)&(loc<2047)&valid[u,ix],loc==-1).all()
    assert not valid[:,-1].any() and cnt.sum()==info['T_d']['eligible'] and use.sum()==info['T_d']['nonempty']
    b=bytearray(os.pread(inputs['tokens'][0],393216,393216*(k-1)))
    assert len(b)==393216
    tokens=(t.frombuffer(b,dtype=t.int16).cuda().long()&65535).reshape(96,2048)
    assert ((tokens[u,ix]|(tokens[u,ix+1]<<32)).masked_fill(~use,-1)==pair).all()
    sc=typed('T512',t.uint8)
    co=sc[256:384].view(t.int32)
    ok0=((co[7]>>ar(32))&1).bool()
    vals=sc[:256].view(F)
    assert (vals[~ok0]==0).all() and (co[:2]==valid.reshape(2,-1).sum(1)).all() and (sc[483:]==0).all()
    ce=get('CE').double()
    assert (ce[~valid[:,:-1]]==0).all()
    f=get('F').reshape(96,U)[:,ids].double()
    e=get('E').reshape(96,U)[:,ids].double().abs()
    assert f[use].isfinite().all() and (e[~use]==0).all()
    current=tokens[u,ix]
    previous=tokens[u,(ix-1).clamp_min(0)].masked_fill(ix==0,-1)
    prior=((tokens==current[:,None])&(ar(2048)<ix[:,None])).sum(1)
    rows=t.stack([cnt,loc,previous,current,tokens[u,ix+1],prior,ce[u,ix],ce.sum(1),e.sum(1)],1).double()
    rows[~use,2:]=t.nan
    # Within-row opportunity counts, same token vs shifted target and successor loss.
    match=(tokens[:,:-1,None]==pairs.flatten())&valid[:,:-1,None]
    target=(tokens[:,1:,None]==pairs.flatten())&valid[:,:-1,None]
    counts=t.stack([match.sum(1),target.sum(1),(match*ce[:,:,None]).sum(1),(target*ce[:,:,None]).sum(1)],2)
    layers=t.stack([get(s).reshape(3,U)[:,ids].double() for s in ('theta','grad','movement','alignment','moment1','moment2')])
    mu=t.stack([e.sum(0),div(cnt.double()@f.nan_to_num().abs(),cnt.sum())])
    return rows,counts,vals.masked_fill(~ok0,t.nan),layers,mu,f.nan_to_num()
def token_lock():
    f,h=inputs['tokens']
    assert os.fstat(f).st_size==11423711232
    a=hashlib.sha256()
    for off in range(0,11423711232,16<<20):a.update(os.pread(f,16<<20,off))
    assert a.hexdigest()==h
