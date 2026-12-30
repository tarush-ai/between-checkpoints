"""D001 serial, separately restartable validation. Direct U truth for every address."""
import json,time,os,math
from pathlib import Path
import torch as t
import historical as h
from gradient import observe,isolate,timer
from wave09 import isolated_native_half,compare_population
from experiments.after_run.organization.dc_v1.learning import restore
from experiments.after_run.organization.dc_v1.records.reduce import energy,nx09_controls
D="cuda:0"
digest=h.digest

def plan(s):
    roster=[json.loads(v) for v in Path(__file__).with_name("forecast.csv").read_text().splitlines()]
    assert digest(roster)=="64021fb0f24c5150b0b436d2eb5d40cf4e0726f5892749c133507f09c113539a"
    i=int(os.environ["DC_AGE"])
    p=roster[i]
    k,l=p["k"],p["layer"]
    assert k==h.dates[0] and i==p["age"]
    eligible=t.tensor(h.doc("dataset")["availability"],device=D,dtype=t.bool).view(16,-1)
    a=s.arch
    assert [h.sha(a[key].contiguous().cpu().numpy().tobytes()) for key in ("E","A2")]==p["fields"]
    raw=energy(a["E"].double().flatten(1),a["A2"].double().flatten(1))
    ok=eligible.flatten()&raw["valid"]&~raw["inconsistent"]
    assert [float(raw[key][ok].median()) for key in ("energy","lower")]==p["cutoffs"]
    v=ok.view(16,-1)[l]
    assert p["eligible"]==int(eligible[l].sum())
    tie=t.randperm(1536,device=D,generator=t.Generator(device=D).manual_seed(p["seed"]+9910))
    order=tie[raw["energy"].view(16,-1)[l,tie].argsort(stable=True)]
    order=order[v[order]]
    forecast=t.zeros(1536,dtype=t.double,device=D)
    forecast[order]=.20*(t.arange(len(order),device=D,dtype=t.double)+.5)/len(order)
    assert p["permutation"]==digest(tie.tolist()) and p["activity"]==digest(forecast.tolist())
    p.update(ids=list(range(1536)),eligible=eligible[l].tolist(),tie_order=tie.tolist(),parent=s.parent)
    for pair in p["cases"]:
        for name in ("unit","peer"):
            if pair.get(name) is not None:assert v[pair[name]]
    writers=s.tr.model.transformer.blocks[l].ff_out.weight.detach().T.clone()
    return p,dict(E=a["E"][:,l].clone(),A2=a["A2"][:,l].clone(),writers=writers,forecast=forecast,ids=p["ids"])

def bound():
    assert t.cuda.mem_get_info()[0]>10*1024**3 and not (Path.cwd()/"STOP").exists()

@t.no_grad()
def gram(c):
    """Use observed rounded dp, and independently derive the ideal chain from observed a,c,b."""
    x=c["x"].detach().view(-1,384)
    w,_,gain=c["params"]
    wu,wg=w.to(c["dpfull"].dtype).double().chunk(2,0)
    u,g=wu*gain.double(),wg*gain.double()
    dp=c["dpfull"].reshape(-1,3072)
    coeff_u=u.square().sum(1)
    coeff_g=g.square().sum(1)
    coeff_x=2*(u*g).sum(1)
    out=t.zeros((6,1536),device=D,dtype=t.double)
    for j in range(0,len(x),1024):
        z=slice(j,j+1024)
        r=x[z].double()
        inv=(r.square().mean(1,True)+1e-6).reciprocal()
        dc,da=dp[z].double().chunk(2,-1)
        b=c["bfull"].reshape(-1,1536)[z].double()
        up,gate=c["pair"].detach().reshape(-1,3072)[z].double().chunk(2,-1)
        sig=gate.sigmoid()
        au=r@u.T
        ag=r@g.T
        def calc(dc,da):
            diag=dc.square()*coeff_u+da.square()*coeff_g
            cross=dc*da*coeff_x
            corr=(dc*au+da*ag).square()*inv*(1+1e-6*inv)/384
            return (diag+cross-corr)*inv,diag*inv,(diag+cross)*inv
        full,diag,norad=calc(dc,da)
        approx=calc(b*gate*sig,b*up*sig*(1+gate*(1-sig)))[0]
        out+=t.stack([v.sum(0) for v in (b.square(),full,diag,norad,approx,(diag-norad).abs())])
    assert out.isfinite().all() and (out>=0).all()
    return out

def census(s,p,obs,c,mu):
    begin=timer()
    allowed=t.tensor(p["eligible"],device=D)
    sample=t.tensor(p["panel"]["random"]["ids"],device=D)
    assert allowed[sample].all() and len(sample)==32
    expect=gram(c)
    middle=timer()
    mask=t.ones_like(c["bfull"][...,0],dtype=t.bool)
    ticks=[]
    def fence():
        bound()
        if len(ticks) in (1,24,48,72):
            print("CENSUS",p["age"],mu,len(ticks)*16,timer()-middle,flush=True)
        ticks.append(time.monotonic())
    truth=isolated_native_half(c["x"],c["z"],c["pair"],c["dpfull"],mask,fence)
    end=timer()
    assert len(ticks)==96
    # An independent per-address tensor and autograd traversal on a frozen random panel.
    for j in sample.tolist():
        x=isolate(c,j)
        assert t.equal(x.double().square().sum(),truth[j])
    print("TIMING",json.dumps(dict(age=p["age"],half=mu,gram=middle-begin,truth=end-middle,
        direct=timer()-end,peak=t.cuda.max_memory_allocated(),addresses=1536,audit=len(sample))),flush=True)
    for field,v in zip(("B","gram","linear_only","norad","port_gram","abs_interaction","U"),[*expect,truth]):
        obs[field]=obs.get(field,0)+v

def run_pair(s,p,obs):
    k=p["k"]
    tr=s.tr
    checkpoints=[]
    for pass_id in (0,1):
        h.ref.restore_parent(s)
        h.check.verify(tr,s.records[str(k)])
        assert h.ref.state(tr)==s.parent
        for u in range(k+1,k+21):
            bound()
            batch,pred=h.data(u)
            if u==k+1 and pass_id:
                tap=h.taps.Taps(tr,pred,h.ref.Take(),lambda _:None)
                try:
                    tap.arm()
                    with observe(tr.model.transformer.blocks[p["layer"]],lambda c,mu:census(s,p,obs,c,mu)):
                        loss=restore.advance(tr,batch)
                    assert t.equal(t.cat(tap.ce),s.arch["CE"])
                    assert t.equal(t.stack(tap.a2).view(2,16,1536),s.arch["A2"])
                    seen=t.stack([tap.errors[i,j] for i in (0,1) for j in range(16)]).view(2,16,48,1536).permute(0,2,1,3).reshape(96,16,1536)
                    assert t.equal(seen,s.arch["E"])
                    assert t.equal(tap.c.double(),s.arch["clip"][6])
                    obs["clip"]=float(tap.c)
                    obs["norm"]=float(tap.norm)
                finally:tap.close()
                del tap
            else:loss=restore.advance(tr,batch)
            h.check.verify(tr,s.records[str(u)],batch,loss)
            if u==k+1:checkpoints.append(h.ref.state(tr))
            if u in h.dates:
                w,_=h.snapshot(u)
                for n,v in tr.model.named_parameters():assert restore.bits(v,w["model/"+n])
                del w
        print("PARITY",pass_id,k,k+20,checkpoints[-1],flush=True)
    assert checkpoints[0]==checkpoints[1]
    h.ref.restore_parent(s)

def result(p,obs):
    # Only sum-rounding error for this realized native port. No FP64-to-native invariance claim.
    obs["U_error"]=obs["U"]*1e-8+1e-28
    stats=compare_population(p,obs)
    assert bool(stats["stable"]) and int(stats["native_hit"].sum())==p["strict"]
    top=stats["top"]
    labels=t.zeros_like(stats["eligible"])
    labels[top]=True
    common=stats["common"]
    err=(obs["U"]-obs["gram"]).abs()
    relative=err/obs["U"].clamp_min(1e-30)
    def ranked(a):
        tie=t.tensor(p["tie_order"],device=D)
        use=tie[common[tie]]
        return int(labels[use[a[use].argsort(descending=True,stable=True)[:p["shortlist"]]]].sum())
    facts=dict(age=p["age"],W=p["k"],block=p["layer"],step=p["k"]+1,
        denominator=stats["n_common"],targets=len(top),shortlist=p["shortlist"],
        strict=int(stats["native_hit"].sum()),inclusive=int(stats["inclusive"].sum()),
        strict_recall_count=int(stats["raw_common_hits"]),quiet_missed=int((labels&stats["quiet_misses"]).sum()),
        unsupported=int(stats["unsupported_energy"].sum()),zero=int(stats["zero_norm"].sum()),
        unreliable=int(stats["unreliable"].sum()),clip=obs["clip"],gradient_norm=obs["norm"],
        hits={k:int(a["hits"]) for k,a in stats["ranks"].items()},
        ties={k:bool(a["boundary_tie"]) for k,a in stats["ranks"].items()},
        rel_error=t.quantile(relative[common],t.tensor([.5,.95,1.],device=D,dtype=t.double)).tolist(),
        misses=int(((err>1.e-20+.01*obs["U"])&common).sum()),stable=bool(stats["stable"]),
        random_hits=int(labels[p["panel"]["random"]["ids"]].sum()),cases=p["cases"])
    facts["hits"].update(no_radial=ranked(obs["norad"]),port_gram=ranked(obs["port_gram"]))
    public={k:v for k,v in facts.items() if k!="ties"}
    print("RESULT",json.dumps(public,allow_nan=False),flush=True)
    # Keep only derived energies for permitted addresses in private evidence.
    payload=dict(report=facts,pin=digest(p),indices=common.nonzero().flatten().tolist(),
                 metrics={k:obs[k][common].tolist() for k in ("U","B","gram","linear_only","norad","port_gram","forecast")})
    path=Path("census.seal")
    with path.open("x") as f:
        json.dump(payload,f,allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    assert digest(h.doc_from_path(path))==digest(payload)
    print("CENSUS_SEAL",digest(payload),h.sha(path.read_bytes()),flush=True)

def validate(stage,s):
    assert stage==os.environ["DC_WAVE_STAGE"]=="D001"
    p,obs=plan(s)
    print("VALIDATOR",p["age"],p["k"],p["layer"],digest(p),flush=True)
    if stage=="D001":
        run_pair(s,p,obs)
        result(p,obs)
