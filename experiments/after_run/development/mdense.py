import gc,traceback
allgrids=[k for k in vis if 'snap'+str(k) in inputs]
assert len(allgrids)==1248
def release():
    gc.collect();t.cuda.empty_cache()
def undertake(name,func,ks):
    release()
    tick('start '+name)
    res,wall=timed(func,ks)
    res.update(seconds=wall,high=cpuinfo())
    save(name,res)
    return wall
chosen=grid() if pilot else vis
saves=sorted(set(allgrids[:4]+allgrids[622:626]+allgrids[-4:])) if pilot else allgrids
anchors0=[dates[0],dates[16],dates[32],dates[48],dates[-1]] if pilot else dates
bench={}
for name,func,ks,total in [('cells',cellrun,chosen,len(vis)),('peers',graph_run,anchors0,64),('maps',weights_run,saves,1248)]:
    tag='m'+('pilot' if pilot else '')+name
    try:
        elapsed=undertake(tag,func,ks)
        bench[name]=[len(ks),elapsed,elapsed*total/len(ks)]
    except Exception as er:
        print('rejected',tag,flush=True)
        traceback.print_exc()
        raise
if pilot:
    release()
    def trial():
        ref=timescope(240)
        k=int(ref[len(ref)//2])
        f=fits(readN(k),readN(k+240),foldmask())
        assert t.isfinite(f).all()
        # Numerical repeat, temporal join, time-split least squares and storage/retrieval fixtures.
        x=readN(0);assert t.equal(x,readN(0))
        q=allseries('role')
        assert q[ok].isfinite().all()
        y=q[ok].flatten(1)[:,:8]
        z=y[:,:6];L=z.T@z+1e-5*t.eye(6,device=dev,dtype=F)
        close(t.linalg.solve(L,z.T@y[:,6]),t.linalg.lstsq(L,(z.T@y[:,6])[:,None]).solution[:,0],1e-7)
        tensorfile('trial',f)
        return dict(lookback=240,roles=list(q.shape))
    r0,elapsed=timed(trial)
    bench['trial']=[1,elapsed,elapsed]
save(req['mode'],dict(bench=bench,resources=cpuinfo()))
