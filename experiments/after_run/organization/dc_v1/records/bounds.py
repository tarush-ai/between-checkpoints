"""Outward CUDA arithmetic conditional on supplied boxes. No optimizer implication."""
from dataclasses import dataclass
from .credit import finite
from .lineage import require


def up(x):
    import torch as t
    return t.nextafter(x,t.full_like(x,t.inf))


def down(x):
    import torch as t
    return t.nextafter(x,t.full_like(x,-t.inf))


@dataclass(frozen=True)
class Box:
    lo: object
    hi: object

    def __getitem__(self, key):
        return Box(self.lo[key], self.hi[key])

    def __neg__(self):
        return Box(-self.hi, -self.lo)

    def __add__(self, other):
        return Box(down(self.lo+other.lo),up(self.hi+other.hi))

    def __sub__(self, other):
        return self + (-other)

    def __mul__(self, other):
        import torch as t
        p = t.stack([x*y for x in (self.lo,self.hi) for y in (other.lo,other.hi)])
        return Box(down(p.amin(0)),up(p.amax(0)))

    def half(self):
        return Box(down(.5*self.lo),up(.5*self.hi))

    def sq(self):
        import torch as t
        a,b = self.lo*self.lo, self.hi*self.hi
        l = t.where((self.lo <= 0) & (self.hi >= 0), 0., t.minimum(a,b))
        return Box(down(l).clamp_min(0),up(t.maximum(a,b)))

    def meet(self, other):
        return Box(self.lo.maximum(other.lo),self.hi.minimum(other.hi)).checked()

    def checked(self):
        finite(self.lo, self.hi)
        require((self.lo <= self.hi).all(), "empty enclosure")
        return self

    def sum(self, dim=0):
        # Balanced pairwise tree with outward rounding at every level.
        q = Box(self.lo.movedim(dim,0), self.hi.movedim(dim,0))
        require(len(q.lo) > 0, "empty sum")
        while len(q.lo) > 1:
            import torch as t
            if len(q.lo)%2:
                z = t.zeros_like(q.lo[:1])
                q = Box(t.cat([q.lo,z]),t.cat([q.hi,z]))
            q = q[::2]+q[1::2]
        return q[0]

    def values(self):
        self.checked()
        return (self.lo, self.hi)


def exact(x):
    return Box(x,x)


def around(x, error):
    finite(x,error)
    require(error.shape == x.shape and (error >= 0).all(), "error")
    return Box(down(x-error),up(x+error))


def lengths(x, e):
    y = around(x,e)
    require((x >= 0).all(), "length")
    return Box(y.lo.clamp_min(0),y.hi)


def nx_padding(x):
    return up(up(x.abs()*2e-10)+1e-14)


def _prepare(a,r,e,chord,r_error,e_error,chord_error):
    finite(a,r,e,chord)
    require(len(a) >= 3 and a.shape == r.shape and e.shape == a[1:].shape
            and chord.shape == a.shape[1:], "length sequence")
    R,E,H = lengths(r,r_error), lengths(e,e_error), lengths(chord,chord_error)
    for x,y,z in ((R[1:],R[:-1],E),(R[0],R[-1],H)):
        require(((x-y).lo <= z.hi).all() and ((y-x).lo <= z.hi).all()
                and (z.lo <= (x+y).hi).all(), "triangle")
    return exact(a), R,E,H


def _projection(r, anchor, dist):
    return (r.sq()+anchor.sq()-dist.sq()).half()


def enclose(a,r,e,chord,r_error,e_error,chord_error):
    """Primary calculation. One chord per incident edge, no direction input."""
    import torch as t
    A,R,E,H = _prepare(a,r,e,chord,r_error,e_error,chord_error)
    zero = exact(t.zeros_like(chord))
    left,right = [zero],[zero]
    for i in range(len(e)):
        left.append(left[-1]+E[i])
        right.append(right[-1]+E[-1-i])
    right.reverse()
    def distance(i,anchor,l,u):
        if i == anchor:
            return zero
        if i in (0,len(a)-1):
            return H.meet(Box(zero.lo,l.hi))
        limits = Box((H-u).lo.maximum(zero.lo),l.hi.minimum((H+u).hi))
        limits = limits.meet(Box((R[i]-R[anchor]).lo.maximum((R[anchor]-R[i]).lo),
                                 (R[i]+R[anchor]).hi))
        return limits.meet(l) if abs(i-anchor) == 1 else limits
    X = []
    for i in range(len(a)):
        p = _projection(R[i],R[0],distance(i,0,left[i],right[i]))
        q = _projection(R[i],R[-1],distance(i,len(a)-1,right[i],left[i]))
        X.append(A[-1]*q-A[0]*p)
    net = A[-1]*X[-1]-A[0]*X[0]
    direct = (A[-1]-A[0])*(X[0]+X[-1])-net
    chain = -net
    for i in range(len(e)):
        chain = chain+(A[i+1]-A[i])*(X[i]+X[i+1])
    return dict(net2=net.values(), direct=direct.values(), chain=chain.values(),
                projection=[x.values() for x in X], assumption="literal-scalar-length-boxes")


def referee(a,r,e,chord,r_error,e_error,chord_error):
    """Independent identity and coefficient expansion. Receives no vote or proposed box."""
    import torch as t
    A,R,E,H = _prepare(a,r,e,chord,r_error,e_error,chord_error)
    gram = (R[0].sq()+R[-1].sq()-H.sq()).half()
    net = A[0].sq()*R[0].sq()+A[-1].sq()*R[-1].sq()
    cross = A[0]*A[-1]*gram
    net = net-cross-cross
    direct = (A[-1]-A[0]).sq()*gram-A[0]*A[-1]*H.sq()
    def anchor_dot(i, end):
        if i == end:
            return R[i].sq()
        if i in (0,len(a)-1):
            return gram
        side = E[:i] if end == 0 else E[i:]
        other = E[i:] if end == 0 else E[:i]
        low = (H-other.sum()).lo.maximum(t.zeros_like(chord))
        high = side.sum().hi.minimum((H+other.sum()).hi)
        d = Box(low,high).checked()
        if len(side.lo) == 1:
            d = d.meet(side[0])
        return (R[end].sq()-d.sq()+R[i].sq()).half()
    chain = -net
    for i in range(len(a)):
        coeff = A[min(len(a)-1,i+1)]-A[max(0,i-1)]
        chain = chain+coeff*(A[-1]*anchor_dot(i,len(a)-1)-A[0]*anchor_dot(i,0))
    return dict(net2=net.values(), direct=direct.values(), chain=chain.values())


def votes(boxes, floor, fraction=.1):
    finite(floor)
    net = Box(*boxes["net2"]).checked()
    require(fraction > 0 and (floor >= 0).all() and (net.hi >= 0).all()
            and floor.shape == net.hi.shape, "floor")
    valid = net.lo > up(floor*floor)
    threshold = up(net.hi*fraction)
    def winner(key):
        j = Box(*boxes[key]).checked()
        return ((j.lo > threshold).long()-(j.hi < -threshold).long())*valid
    d, c = winner("direct"),winner("chain")
    return dict(direct=d,chain=c,flip=d*c < 0,abstain=(d*c == 0),net_supported=valid)


def audit(boxes, truth, floor, fraction=.1):
    """One failed numerical enclosure invalidates the cohort, including abstentions."""
    for key in ("net2","direct","chain"):
        b, x = Box(*boxes[key]).checked(), truth[key]
        finite(x)
        require(b.lo.shape == b.hi.shape == x.shape == floor.shape, "truth shape")
        failures = (x < b.lo) | (x > b.hi)
        if failures.any():
            return dict(valid=False, failed=key, failures=failures, n=x.numel(), precision=None)
    v = votes(boxes,floor,fraction)
    calls = ~v["abstain"]
    good = truth["net2"] > floor.square()
    for key in ("direct","chain"):
        good &= (truth[key].sign() == v[key]) & (truth[key].abs() > fraction*truth["net2"])
    return dict(valid=True,n=calls.numel(),calls=calls.sum(),abstain=(~calls).sum(),
                correct=(calls & good).sum(),coverage=calls.double().mean(),
                precision=good[calls].double().mean() if calls.any() else None)


def witness(a, paths, radius, chord, anchors, floor, tolerance):
    """Independent primal recheck of proposed completions against ALL supplied anchors."""
    from .credit import writer
    finite(a,paths,radius,chord,floor)
    require(len(paths) == 2 and 0 in anchors and len(a)-1 in anchors and
            radius.shape == a.shape and chord.shape == a[1:].shape and tolerance >= 0,
            "witness")
    result = []
    for path in paths:
        for i, endpoint in anchors.items():
            finite(endpoint)
            require(path[i].shape == endpoint.shape and
                    ((path[i]-endpoint).abs() <= tolerance).all(), "anchor")
        require(((path.norm(dim=-1)-radius).abs() <= tolerance).all() and
                ((path.diff(dim=0).norm(dim=-1)-chord).abs() <= tolerance).all(), "length")
        result.append(writer(a,path,floor)["chain"])
    return dict(paths=result, opposite=result[0]["winner"]*result[1]["winner"] < 0,
                tolerance=tolerance, scope="geometric only")
