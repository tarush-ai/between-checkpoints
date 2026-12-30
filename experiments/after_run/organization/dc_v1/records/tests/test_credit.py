"""Synthetic planted reversals, compatible histories and outward arithmetic controls."""
import pytest
import torch as t
from experiments.after_run.organization.dc_v1.records import bounds, credit, reader, lineage


def puzzle(x):
    r = x([1,1,1])
    e = x([2,2]).sqrt()
    c = x(2).sqrt()
    # Writers e1, -e1, e2 would fail the first chord. e1, e3, e2 is feasible.
    return dict(a=x([1,-2,3]),r=r,e=e,chord=c,r_error=bounds.nx_padding(r),
                e_error=bounds.nx_padding(e),chord_error=bounds.nx_padding(c))


def test_single_middle_and_false_positive(tensor):
    x = tensor
    args = puzzle(x)
    p = bounds.enclose(**args)
    q = bounds.referee(**args)
    a = args["a"]
    actual = credit.writer(a,x([[1,0,0],[0,0,1],[0,1,0]]),x(0))
    truth = dict(direct=actual["direct"]["J"],chain=actual["chain"]["J"],net2=actual["net2"])
    for result in (p,q):
        assert bounds.audit(result,truth,x(0))["valid"]
        for name in truth:
            lo,hi = result[name]
            assert lo <= truth[name] <= hi and hi-lo < 1e-6
    lo,hi = p["projection"][1]
    assert lo <= 0 <= hi
    # Same implied winner can conceal a wholly wrong interval. Check coverage before signs.
    fake = dict(p,chain=(truth["chain"]+1,truth["chain"]+2))
    assert bounds.votes(fake,x(0))["chain"] == bounds.votes(p,x(0))["chain"]
    report = bounds.audit(fake,truth,x(0))
    assert not report["valid"] and report["precision"] is None
    bad = dict(args,e=x([3,1]))
    with pytest.raises(lineage.Invalid):
        bounds.enclose(**bad)


def test_opposite_completions_and_refusal(tensor):
    x = tensor
    paths = x([[[1,0,0],[0,0,1],[1,0,0],[0,1,0]],
               [[1,0,0],[0,0,1],[-1,0,0],[0,1,0]]])
    a = x([1,1,-1/3,3])
    r = x([1,1,1,1])
    e = x([2,2,2]).sqrt()
    anchor = {0:paths[0,0],3:paths[0,3]}
    pair = bounds.witness(a,paths,r,e,anchor,x(0),1e-12)
    assert pair["opposite"]
    box = bounds.enclose(a,r,e,e[0],bounds.nx_padding(r),bounds.nx_padding(e),
                         bounds.nx_padding(e[0]))
    assert bounds.votes(box,x(0))["abstain"]
    for witness in pair["paths"]:
        lo,hi = box["chain"]
        assert lo <= witness["J"] <= hi
    changed = paths.clone()
    changed[1,2,1] = .1
    with pytest.raises(lineage.Invalid):
        bounds.witness(a,changed,r,e,anchor,x(0),1e-12)


def test_temporal_and_gauge_controls(tensor):
    x = tensor
    u,h = x([[1,0],[3,0],[3,0]]),x([[1,0],[1,0],[2,0]])
    z = credit.conventions(u,h,x([[1,1],[2,1],[3,1]]),[0,20,40],20,[1,0])
    assert z["native"]["chain"]["A"][-1] == 3 and z["native"]["direct"]["A"][-1] == 2
    assert z["native"]["flip"][-1] and not z["reordered_control"]["flip"][-1]
    grids = credit.nested(u,h,[0,20,40],20,[40,20])
    assert grids["absolute"]["parity"] == 1
    reversed_orientation = credit.path(-u,h)
    assert reversed_orientation["flip"][-1] and reversed_orientation["chain"]["A"][-1] == -3
    assert z["reader_gain"]["margin"].equal(z["native"]["margin"])
    rot = x([[0.,1.],[-1.,0.]])
    assert credit.path(u@rot,h@rot)["chain"]["A"].equal(z["native"]["chain"]["A"])
    u[1],h[1] = u[1]@rot,h[1]@rot
    moved = credit.path(u,h)
    assert moved["margin"].equal(z["native"]["margin"])
    assert moved["chain"]["A"][-1] != z["native"]["chain"]["A"][-1]
    with pytest.raises(lineage.Invalid):
        credit.chronological([10,11,13],1)
    cross = credit.excursions(x([1,0,-1,1]))
    assert cross["same_sign_return"] and cross["count"] == 2 and not cross["parity"]
    assert credit.excursions(x([1,4,1]))["adjacent_cancel"].all()
    quiet = credit.excursions(x([1,1,1]))
    assert not (quiet["below"] | quiet["above"] | quiet["crossings"]).any()


def test_channel(tensor):
    x = tensor
    u,h = x([[1],[3],[3]]),x([[1],[1],[2]])
    scores = x([[1,1,3,3],[3,6,3,6]])
    edges = [{"from":[i,str(i)],"to":[i+1,str(i+1)],"contrast":"A-B",
              "carry_verified":True} for i in range(2)]
    args = dict(u=u,h=h,scores=scores,margins=x([1,3,6]),errors=scores*0,
                production_error=x([0,0,0]),dates=[0,1,2],edges=edges,identity=["0","1","2"],
                eligible=x([1,1]).bool(),recorded=x([[0,2,2,-2],[3,0,3,3]]))
    out = credit.check_channel(**args)
    assert out["direct"] is None and out["chain"]["A"] == 3 and out["chain"]["B"] == 2
    scalar = credit.from_j(args["margins"],out["adjacent_J"],x([0]*3),x([0]*2),[0,1,2])
    assert scalar["direct"] is None and scalar["chain"]["absolute"] == 1
    sparse = credit.check_channel(**args,direct_scores=x([1,2,3,6]),direct_errors=x([0]*4))
    assert sparse["direct"]["absolute"] == -1
    for variant in (dict(eligible=x([1,0]).bool()),dict(scores=scores.flip(0)),
                    dict(recorded=-args["recorded"]),dict(margins=x([1,3,6.01]))):
        with pytest.raises(lineage.Invalid):
            credit.check_channel(**dict(args,**variant))
    edges[1]["carry_verified"] = False
    with pytest.raises(lineage.Invalid):
        credit.check_channel(**args)


def test_signed_absolute_and_polar(tensor):
    x = tensor
    d,j = x([-5,0,1,.021]),x([1,8,.02,1])
    out = credit.classify(d,j,x([0,0,0,.002]),j*0)
    assert out["signed"].equal(x([1,1,0,1]))
    assert out["absolute"].equal(x([-1,0,0,0]))
    a,d = x([1,-1,3]),x([[1,0],[1,1],[0,2]])
    scale = x([2,4,.5])
    first = credit.writer(a,d,x(0),True)
    other = credit.writer(a/scale,d*scale[:,None],x(0),True)
    assert t.allclose(first["chain"]["J"],other["chain"]["J"])


def test_two_reader_histories(tensor):
    x = tensor
    # Intermediate H is e1. Its score is fixed while the e2 coordinate is invisible.
    h = x([[0,0],[1,0],[0,1]])
    ends = x([[1,1],[1,1]])
    middle = dict(H=h[1:2],y=x([1]),err_H=x([[0,0]]),err_y=x([0]),radius=x([2,2]))
    out = reader.reader_chain(h,h*0,ends,ends*0,[middle])
    assert out["absolute"] == 0
    for s in (-1,1):
        u = x([[1,1],[1,s],[1,1]])
        path = credit.path(u,h)
        assert path["chain"]["absolute"][-1] == s
        assert path["margin"][1] == 1 and (u[1]-ends).norm(dim=1).max() <= 2
        assert out["chain"][0] <= path["chain"]["J"][-1] <= out["chain"][1]
    stronger = dict(H=x([[1,0],[0,1]]),y=x([1,1]),err_H=x([[0,0],[0,0]]),
                    err_y=x([0,.001]),radius=x([2,2]))
    assert reader.reader_chain(h,h*0,ends,ends*0,[stronger])["absolute"] == 1


def test_clock_conflict_and_partition(tensor):
    x = tensor
    a,b = x([[0,0],[5,0]]),x([[10,10],[5,-10]])
    z = reader.clocks(a,b,x([[2,8],[7,-1]]),x([[1,1],[.01,.01]]))
    assert z["conflict"][0] and not z["single"][0].any() and z["single"][1,0]
    p = x([[1]])
    rejected = reader.clocks(p,p,p,p*0,(p,p,p*0,p*0,p+2,p*.004))
    assert rejected["partition_reject"].all() and rejected["segment"].all()
    with pytest.raises(lineage.Invalid):
        reader.probe_order(x([[1.]]*64),p,["held"],"held",7)
