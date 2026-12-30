"""CUDA controls for the geometric measurements."""
import torch as t
import measures as op
from studies import require_pass, held_skill


def qualify(device):
    if t.device(device).type!='cuda':
        raise ValueError("CUDA only")
    def tensor(v,dtype=t.float64):
        return t.tensor(v,device=device,dtype=dtype)
    def same(a,b,tag,tol=1e-10):
        require_pass(t.allclose(a,b,atol=tol,rtol=tol,equal_nan=True),tag)
    x=tensor([[-1.,1,0],[1,1,0],[-1,-1,0],[1,-1,0]])
    z=x*tensor([-1,0,0])
    p=op.line(x,z)
    same(p[[0,1,2,3,4,5,6,7,8,9,10]],tensor([.5,-1,-.5**.5,.5**.5,.5,0,0,.5,.5,0,0]),"line")
    same(op.line(x,z*2)[[6,7]],tensor([.5,1]),"scale")
    same(op.line(x+3,z-4),p,"centering")
    require_pass(op.line(x,z*0).isnan().all(),"zero line")
    acct=op.account(t.stack([x*2,-x+1],1),x+1)
    same(acct['variationShare'],tensor([2,-1]),"signed cancellation")
    same(acct['variationGram'].sum(),tensor(1.),"Gram")
    same(held_skill(x,3*x+2,tensor([0,1,0,1],t.long)),tensor(1.),"held slope")
    # Entrants for which neither, scale, signal or either operand suffices.
    test=op.frozen(tensor([1,2,1,2]),tensor([3,3,3,3]),
                   tensor([2,2,4,4]),tensor([1.5,1,2,1]),1.)
    require_pass(test['after'].all() and not test['before'].any(),"entrants")
    same(test['cell'],tensor([0,1,2,3],t.long),"four paths")
    require_pass(op.frozen(tensor([0]),tensor([1]),tensor([2]),tensor([1]))['cell'][0]==-1,
                 "zero handling")
    m=tensor([[1.,1.,1.,1.]])
    v=tensor([[4.,4.,1.,1.]])
    chosen=tensor([True,True,False,False],t.bool)
    step=op.discount(m,v,4,chosen)
    same(step[:,0],tensor([.5]),"moment share")
    same(step[:,1],tensor([.2]),"weighted share",1e-7)
    same(step[:,4],tensor([0]),"odds closure")
    same(op.split_gradient(x,-x)[3],x*0,"opposed gradients")
    same(op.innovation(m,m*.9**7,7,.9),m*0,"carry")
    visible=t.ones(2501,device=device,dtype=t.bool)
    visible[1400]=False
    day=tensor([0,20,1250,2500],t.long)
    cal=op.schedules(day,tensor([[0],[1],[0],[1]],t.bool),
                     tensor([0,0,0,0],t.bool),visible)
    same(cal["publicFirst"],tensor([2500],t.long),"public support")
    same(cal["observedEntry"],tensor([1],t.long),"gap")
    same(cal["publicEntry"],tensor([0],t.long),"public gap")
    unit=t.eye(384,dtype=t.float64,device=device)
    turn=op.turning(unit[:2],t.stack([unit[0],-unit[0]]))
    same(turn,tensor([0,-1,0,-1,0]),"turning allocation")
    pairs=list(op.candidates(t.stack([unit[0],unit[0],-unit[0],unit[1]]),
                             tensor([0,1,1536,3072],t.long),tile=2))
    same(t.stack([r['population'] for r in pairs]).sum(),tensor(5,t.long),"pair denominator")
    same(t.cat([r['cosine'] for r in pairs]),tensor([-1.,-1.]),"pair signs")
    # Analytic derivative compared with a central difference on synthetic arrays only.
    X=unit[:4]+.2*unit[8]
    weights=t.stack([unit[0]+unit[1],.4*unit[8]-.1*unit[1]])
    e=op.unit(unit[0]+unit[8])
    gain=unit.new_ones(384)
    mask=gain.bool()
    slope=op.slopes(X,gain,weights,e,mask)
    def value(a):
        h=a*t.rsqrt(a.square().mean(1,True)+1e-6)*gain
        up,gate=(h@weights.T).unbind(1)
        return t.nn.functional.silu(gate)*up
    same(slope[:,1],value(X),"baseline")
    delta=1e-5
    same(slope[:,4]-1,(value(X+delta*e)-value(X-delta*e))/(2*delta),"slope",1e-6)
    return dict(line=p,step=step,turn=turn,slope=slope)
