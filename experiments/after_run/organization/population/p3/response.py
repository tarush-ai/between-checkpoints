"""Adaptive P2 discriminator. Use existing panel representations only, no new replay."""
def response_test(w,new,b,h,h1,j):
    x=h[panelmap['fold']>=3][:,later].flatten(0,1).double()
    x1=h1[panelmap['fold']>=3][:,later].flatten(0,1).double()
    def coefficients(a,source):
        up,gate,d=rows(source,b,j)
        r=radius(a)[:,None]
        u,g=(a@up.T)/r,(a@gate.T)/r
        p=g.sigmoid()
        first=(g*p/r).mean(0)
        second=(u*p*(1+g*(1-p))/r).mean(0)
        radial=-((u*g*p*(2+g*(1-p))/(384*r.square())).T@a)/len(a)
        return scale(up,first),scale(gate,second),radial,d
    def terms(A):
        return join2(*[dot(v,A[-1]) for v in A[:-1]])
    before=coefficients(x,w)
    parts=terms(before)
    effect=parts.sum(1)
    r=parts[:,:2].sum(1)
    after=terms(coefficients(x1,new)).sum(1)
    shifted=terms(coefficients(x1,w)).sum(1)-effect
    u,g,d=rows(new,b,j)
    a=keys(b)
    frozen=dict(w)
    for key in a[:2]:frozen[key]=new[key]
    local=terms(coefficients(x,frozen)).sum(1)-effect
    g0=rng(77006+b)
    null=t.stack([dot(before[0]+before[1]+before[2],scale(unit(before[3][perm(len(j),g0)]),norm(before[3]))) for _ in range(16)])
    floor=.01*rms0(effect)+1e-9
    margin=t.maximum(.01*rms0(after-effect),T(1e-10))
    supported=effect.abs()>floor
    return dict(b=b,n=len(j),valid=supported.sum(),negative=(effect < -floor).sum(),
        terms=quant(parts),turns=signreport(local,after-effect,margin,margin),
        substitution=quant(join2(local,shifted,after-effect)),
        up=signreport(parts[:,0],effect,floor,floor)['cells'],
        gate=signreport(parts[:,1],effect,floor,floor)['cells'],
        raw=signreport(r,effect,floor,floor)['cells'],
        shuffled=quant((null< -floor).sum(1).double()),
        shuffledSupported=quant((null.abs()>floor).sum(1).double()),
        alignment=quant(join2(dot(unit(before[0]),unit(before[-1])),dot(unit(before[1]),unit(before[-1])))))

