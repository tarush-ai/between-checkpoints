"""Detached CUDA coordinate fixture for the equal-next construction. No trainer or model copy."""
from common11 import *
from experiments.after_run.organization.dc_v1.learning import memory
from experiments.after_run.organization.dc_v1.learning.restore import bits
def kernel(p,m,v,g,k,group):
    import torch.optim._functional as opt
    p,m,v,g=[u.clone().contiguous() for u in (p,m,v,g)]
    # Native noncapturable step counters reside on host. For this fixture avoid host scalar
    # tensor operations by evaluating the same CUDA value schedule explicitly.
    b1,b2=group["betas"]
    lr=group["lr"]
    print("FIXTURE",k,flush=True)
    t._foreach_mul_([p],1-lr*group["weight_decay"])
    t._foreach_lerp_([m],[g],1-b1)
    t._foreach_mul_([v],b2)
    t._foreach_addcmul_([v],[g],[g],1-b2)
    den=t._foreach_sqrt([v])
    t._foreach_div_(den,(1-b2**(k+1))**.5)
    t._foreach_add_(den,group['eps'])
    t._foreach_addcdiv_([p],[m],den,-lr/(1-b1**(k+1)))
    return p,m,v
def construct(info,start,k):
    p,m,v,g=start
    original=kernel(*start,k,info)
    base=memory.forecast(*start,k,info)
    b1,b2=info["betas"]
    # Variance is multiplied by four at entry. Solve for the old first moment
    # to preserve the coming bias-corrected ratio including epsilon.
    var=v*4
    v1=b2*var.double()+(1-b2)*g.double().square()
    den=(v1/(1-b2**(k+1))).sqrt()+info['eps']
    prior_m=((base['m']*den/base['denominator']-(1-b1)*g.double())/b1).float()
    feasible=memory.feasibility(prior_m,var,k,b1,b2)['feasible']
    test=kernel(p,prior_m,var,g,k,info)
    mask=(test[0].view(t.int32)==original[0].view(t.int32))&feasible&(var>v)&(test[2]!=original[2])
    return mask,t.where(mask,prior_m,m),t.where(mask,var,v),original
