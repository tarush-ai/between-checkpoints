"""Autograd replication for selected fixed-probe interior excursions."""
from tasks11 import *
def retain(c,w):
    def at_layer(l):
        # Keep only the fixed residual and the product cotangent on the scored use.
        return tuple(q.detach().clone() for q in [c[l]["x"],c[l]["b"],w[f"blocks.{l}.ff_proj.weight"],w[f"blocks.{l}.ff_norm.weight"]])
    return {l:at_layer(l) for l in (2,8)}
def exits(saved,field):
    ue=field[:,0];wr=field[:,1]
    z=(ue/ue[0]).log()
    tol=T(1.05).log()
    quiet=(wr/wr[0]).log().abs().amax(0)<tol
    starts=(z[-1].abs()<tol)&quiet&(z.amin(0)<-T(1.25).log())
    shown=starts.nonzero().flatten()
    controls=(quiet&~starts).nonzero().flatten()[:8]
    chosen=t.cat([shown,controls])
    if not len(chosen):return dict(eligible=0,verified=0)
    rows=[]
    for state in saved:
        d=[]
        for ix in chosen.tolist():
            l=2 if ix<1470 else 8
            j=visible()[l].nonzero().flatten()[ix if ix<1470 else ix-1470]
            x,upstream,proj,gain=state[l]
            xx=x.detach().requires_grad_()
            u,g=t.nn.functional.linear(clean.normalize(xx)*gain,proj).chunk(2,-1)
            # Explicit full-vector cotangent, no sum over addresses.
            value=u*t.nn.functional.silu(g)
            incoming=t.zeros_like(value)
            incoming[:,j]=upstream[:,j]
            direct=t.autograd.grad(value,xx,incoming)[0]
            d.append(direct.double().square().sum())
        rows.append(t.stack(d))
    direct=t.stack(rows)
    error=(direct-ue[:,chosen]).abs()
    assert (error<1e-20+.01*direct).all()
    y=(direct/direct[0]).log()
    hit=(y[-1].abs()<tol-.002)&(y.amin(0)<-T(1.25).log()-.002)
    return dict(eligible=len(shown),verified=hit[:len(shown)].sum(),controls=len(controls),unexpected=hit[len(shown):].sum(),
              maxError=(error/direct.clamp_min(1e-100)).max(),lowest=y.amin(0),at=y.argmin(0))

