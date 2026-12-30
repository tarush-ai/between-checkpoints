M=len(ids)
def anchors():
    manifest={}
    for i in range((N+127)//128):
        ks=[k for k in vis if k//128==i]
        if not ks:continue
        prefix='tile-s'+str(i)+'-'
        z=json.loads(raw(prefix+'seal'))
        assert z['states']==ks and z['lock']==req['pins']['lock'] and z['plan']==req['plan']
        assert z['code']==next(s['receipt']['worker'] for s in req['parents'] if s['version'].startswith('scan'))
        for name,v in z['files'].items():
            assert inputs[prefix+name][1]==v['digest']
        manifest[i]=(ks,z['files'])
    assert [k for ks,_ in manifest.values() for k in ks]==vis
    return manifest
manifest=anchors()
def load(i,key):
    spec=manifest[i][1][key]
    dtype={'torch.float64':F,'torch.float32':t.float32,'torch.uint8':t.uint8}[spec['dtype']]
    z=arr('tile-s'+str(i)+'-'+key,dtype).view(spec['shape'])
    assert z.numel()*z.element_size()==spec['bytes']
    return z
def tensorfile(name,x):
    return commit(name,memoryview(x.contiguous().cpu().numpy()).cast('B'))
def allseries(key):
    src=t.cat([load(i,key) for i in manifest])
    assert len(src)==len(vis)
    z=t.full((N,*src.shape[1:]),t.nan,device=dev,dtype=src.dtype)
    z[ok]=src
    return z
def leader_screen():
    dam=X[:,:4];v,j=dam.sort(1,descending=True)
    intact=t.stack([S['intact_'+q] for q in names],1)
    competent=ok&(S['copy_margin']>.275)&(S['copy_advantage']>.275)
    good=competent&(v[:,0]>.275)&(v[:,0]-v[:,1]>.025)&(intact[A,j[:,0]]>.275)
    assert good.sum()==24685 and (j[good,0]==0).all()
    return competent,good
