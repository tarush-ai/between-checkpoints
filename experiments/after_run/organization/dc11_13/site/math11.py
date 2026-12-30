from common11 import *
def coeff(x,p,gain):
    u,g=(p.double()*gain.double()).chunk(2,0)
    r=x.double()
    inv=(r.square().mean(-1,True)+1e-6).reciprocal()
    return inv,u.square().sum(1),g.square().sum(1),2*(u*g).sum(1),r@u.T,r@g.T
def jac(f,a,b):
    inv,u,g,z,x,y=f
    left=a.square()*u*inv
    right=b.square()*g*inv
    cross=a*b*z*inv
    radial=(a*x+b*y).square()*inv.square()*(1+1e-6*inv)/f[-1].new_tensor(384.)
    return left+right+cross-radial,left,right,cross,radial
def local(f,a,b,d=384):
    inv,u,g,z,x,y=f
    return (a.square()*u+b.square()*g+a*b*z-(a*x+b*y).square()*inv*(1+1e-6*inv)/d)*inv
def gate(pair):
    up,a=pair.double().chunk(2,-1)
    sig=a.sigmoid()
    return a*sig,up*sig*(1+a*(1-sig))
def test_geometry():
    rng=gen(161)
    def rand(*dims):return t.randn(*dims,generator=rng,device=D,dtype=F)
    x=rand(57,384).requires_grad_()
    g=rand(384)
    w=rand(12,384)/20
    z=(x*(x.square().mean(1,True)+1e-6).rsqrt()*g)@w.T
    s=z[:,:6]*t.nn.functional.silu(z[:,6:])
    f=coeff(x,w,g)
    a,b=gate(z)
    J=jac(f,a,b)[0]
    truth=t.stack([t.autograd.grad(y.sum(),x,retain_graph=True)[0].square().sum(1) for y in s.T],1)
    assert t.allclose(J,truth,rtol=1e-10,atol=1e-14)
    assert t.allclose(local(f,a,b),J,rtol=1e-10,atol=1e-14)
    # Cancellation at a fixed interface. Force two nearly opposite reader messages.
    u=rand(384);v=rand(384)
    u=u/u.norm();v=v-u*(v@u);v=v/v.norm()
    stats=[]
    for scale in (1.,.01,1e-4,1e-6,1e-8,0.):
        r=-u+scale*v
        exact=(u+r).square().sum()
        def gram(a,b):return a@a+b@b+2*(a@b)
        stats.append(t.stack((exact,gram(u,r),gram(u.float(),r.float()).double(),(u.bfloat16().float()+r.bfloat16().float()).double().square().sum())))
    return dict(max_error=(truth-J).abs().max(),near_null=t.stack(stats))

