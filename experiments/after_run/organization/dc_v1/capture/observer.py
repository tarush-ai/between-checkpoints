"""CUDA-only detached arithmetic. No autograd or model re-evaluation."""
import torch as t

from .layout import require, Unsupported


def cuda(*xs):
    require(xs and all(t.is_tensor(x) and x.is_cuda and x.device == xs[0].device for x in xs)
            and xs[0].device.index==t.cuda.current_device(),
            "one assigned CUDA device")


def encode_arg(index, negative, valid, limit):
    cuda(index, negative, valid)
    require(index.dtype == t.int64 and negative.dtype == valid.dtype == t.bool
            and index.shape == negative.shape == valid.shape and 0 < limit <= 2**31
            and ((index >= 0) & (index < limit)).all(), "half position range")
    return (index | (negative.long() << 31)).masked_fill(~valid, 0).to(t.uint32)


def decode_arg(word, valid, limit):
    cuda(word, valid)
    require(word.dtype == t.uint32 and valid.dtype == t.bool and word.shape == valid.shape,
            "arg schema")
    u = word.long()
    idx = u & 0x7fffffff
    require(0 < limit <= 2**31 and (idx < limit).all() and (u[~valid] == 0).all(), "arg data")
    return idx.masked_fill(~valid, -1), (u >> 31).bool()


@t.no_grad()
def combine(left, right):
    """Associative first-index peak merge. Keep invalidity even if another tile is finite."""
    if left is None:
        return right
    n, total, positive, square, peak, index, sign, valid = left
    m, add, count, a2, value, loc, neg, finite = right
    win = (value > peak) | ((value == peak) & (loc < index))
    return (n+m, total+add, positive+count, square+a2, t.where(win,value,peak),
            t.where(win,loc,index), t.where(win,neg,sign), valid & finite)


@t.no_grad()
def summary(a, offset=0, tile=1024):
    cuda(a)
    require(a.ndim == 3 and a.dtype == t.bfloat16 and offset >= 0 and tile > 0, "native product")
    partial = None
    for chunk in a.flatten(0,1).split(tile):
        x = chunk.float()
        finite = t.isfinite(x).all(0)
        peak, idx = x.abs().max(0)
        signed = x.gather(0,idx[None])[0].signbit()
        partial = combine(partial, (len(x), x.sum(0), (x>0).sum(0), x.square().sum(0),
                                    peak, idx + offset, signed, finite))
        offset += len(x)
    return partial


def finish(acc, positions):
    n, total, pos, square, peak, idx, sign, finite = acc
    require(n == positions, "half count")
    valid = finite & total.isfinite() & square.isfinite()
    return dict(mean=total/n, positive=pos.float()/n, A2=square/n,
                peak=peak.masked_fill(~valid,0), arg=encode_arg(idx,sign,valid,n), arg_valid=valid)


@t.no_grad()
def sensitivity(product, b, engine="tiled", fused=None):
    """Return E per row and B,A across rows. Never mask b by target eligibility."""
    cuda(product,b)
    require(product.ndim == 3 and product.shape == b.shape and product.dtype == b.dtype == t.bfloat16,
            "product VJP")
    if engine == "fused":
        if fused is None:
            raise Unsupported("fused BF16 kernel missing")
        return fused(product,b)
    require(engine in ("reference","tiled"), "reducer")
    dtype = t.float64 if engine == "reference" else t.float32
    # Limit temporary precision expansion to a single row even in the oracle.
    rows, energy, absolute = [], 0, 0
    for s, g in zip(product, b):
        z = g.to(dtype)
        term = s.to(dtype)*z
        rows.append(-term.sum(0))
        energy = energy + z.square().sum(0)
        absolute = absolute + term.abs().sum(0)
    return t.stack(rows), energy, absolute


def _inputs(x, gain, wg, wu, gate, up, b, g, eps):
    cuda(x,gain,wg,wu,gate,up,b,g)
    require(x.ndim == wg.ndim == 2 and x.shape == g.shape and gain.shape == (x.size(1),)
            and wg.shape == wu.shape and wg.size(1) == x.size(1) and eps > 0
            and gate.shape == up.shape == b.shape == (len(x),len(wg)), "VJP operands")
    return (v.double() for v in (x,gain,wg,wu,gate,up,b,g))


@t.no_grad()
def analytic(x, gain, wg, wu, gate, up, b, g, eps):
    """03 oracle on bounded site/row slices. Actual b includes upstream scaling."""
    x, gain, wg, wu, a, c, b, g = _inputs(x,gain,wg,wu,gate,up,b,g,eps)
    inv = t.rsqrt(x.square().mean(1,keepdim=True)+eps)
    z = x*inv*gain
    sig = t.sigmoid(a)
    da = b*c*(sig + a*sig*(1-sig))
    dc = b*a*sig
    q = da[...,None]*wg + dc[...,None]*wu
    linear = q*gain
    u = linear*inv[...,None] - x[:,None,:]*(
        (linear*x[:,None,:]).mean(-1,keepdim=True)*inv[...,None].pow(3))
    return dict(u=u, u2=u.square().sum(-1), dot=(u*g[:,None,:]).sum(-1),
                gate_grad=da[...,None]*z[:,None,:], up_grad=dc[...,None]*z[:,None,:],
                gain_grad=q*(x*inv)[:,None,:], writer_grad=(a*sig*c)[...,None]*g[:,None,:])


@t.no_grad()
def gram(x, gain, wg, wu, gate, up, b, g, eps):
    """RMS pullback without sites × neurons × width. Near cancellation is re-evaluated."""
    x, gain, wg, wu, a, c, b, g = _inputs(x,gain,wg,wu,gate,up,b,g,eps)
    p, q = wg*gain, wu*gain
    inv = t.rsqrt(x.square().mean(1,keepdim=True)+eps)
    d = x.size(1)
    sig = a.sigmoid()
    A, B = b*c*sig*(1+a*(1-sig)), b*(a*sig)
    xp, xq = x@p.T, x@q.T
    r = A*xp+B*xq
    aa = A.square()*p.square().sum(1)
    bb = B.square()*q.square().sum(1)
    ab = 2*A*B*(p*q).sum(1)
    # (I - xx'/(d r_rms²))² = I - xx'(1 + eps/r_rms²)/(d r_rms²)
    corr = r.square()*inv.square()*(1+eps*inv.square())/d
    u2 = (aa+bb+ab-corr)*inv.square()
    dot = (A*(g@p.T)+B*(g@q.T)-r*inv.square()*(x*g).mean(1,keepdim=True))*inv
    unstable = (u2 <= 1e-9*(aa+bb+ab.abs()+corr)*inv.square()) & ((aa+bb)>0)
    # Do not silently clamp negative energies. Recompute fragile directions in bounded tiles.
    for index in unstable.nonzero().split(256):
        if not len(index):
            continue
        i,j = index.T
        v = A[i,j,None]*p[j]+B[i,j,None]*q[j]
        v = inv[i]*(v-x[i]*(v*x[i]).mean(1,keepdim=True)*inv[i].square())
        u2[i,j] = v.square().sum(-1)
        dot[i,j] = (v*g[i]).sum(-1)
    require((u2 >= 0).all() and u2.isfinite().all() and dot.isfinite().all(), "Gram arithmetic")
    return dict(u2=u2,dot=dot,refined=unstable)


@t.no_grad()
def estimates(fields, blocks, eps, quiet, reference=False):
    """Horvitz–Thompson totals on two separately declared sampling frames."""
    uses = fields["uses"]
    w = t.where(fields["use_valid"], fields["inclusion"].reciprocal(), 0.)
    strata = t.stack([w*((uses[:,5]==source) & (uses[:,0]==half))
                      for source in (0,1) for half in (0,1)])
    out = []
    for i, block in enumerate(blocks):
        up, gate = block.ff_proj.weight.chunk(2)
        x, a, c, b, g = (fields[name][:,i] for name in ("x","gate","up","b","g"))
        parts = []
        for sl in range(0,len(gate),128 if reference else len(gate)):
            j = slice(sl,sl+(128 if reference else len(gate)))
            r = (analytic if reference else gram)(
                x,block.ff_norm.weight,gate[j],up[j],a[:,j],c[:,j],b[:,j],g,eps)
            q = fields["product"][:,i,j].float().abs() <= quiet
            parts.append(t.stack([strata@v for v in
                         (b[:,j].double().square(),r["u2"],r["dot"],r["u2"]*q)],1))
        out.append(t.cat(parts,-1))
    return t.stack(out,2).reshape(2,2,4,len(blocks),-1).float()


@t.no_grad()
def independent_local_vjp(fixture, atol, rtol, native_atol, native_rtol):
    """Compare 03 routes.gold on both the exact-real and the actual rounded paths."""
    fields = fixture["inputs"]
    x,wg,wu,v,gain,g = (fields[k] for k in ("x","gate","up","writer","gain","g"))
    cuda(x,wg,wu,v,gain,g,fixture["native_dp"],fixture["native_u"],fixture["indices"])
    eps = fields["eps"]
    require(x.ndim==2 and len(x)>0 and fixture["indices"].shape==(len(x),2)
            and all(0<=z<float("inf") for z in (atol,rtol,native_atol,native_rtol)), "VJP fixture")
    inv = t.rsqrt(x.double().square().mean(1,keepdim=True)+eps)
    z = x.double()*gain.double()*inv
    a,c,b = z@wg.double(),z@wu.double(),g.double()@v.double()
    args = (x,gain,wg[None],wu[None],a[:,None],c[:,None],b[:,None],g,eps)
    ref,fast = analytic(*args),gram(*args)
    s = a*a.sigmoid()*c
    exact = dict(u=ref["u"][:,0],b=b,s=s,rms=1/inv[:,0],signed=-s*b)
    for name in ("up","gate","writer","gain"):
        exact[name] = ref[name+"_grad"][:,0].sum(0)
    def close(a,b,abs_tol,rel_tol):
        cuda(a,b)
        return (a.shape==b.shape and bool(((a.double()-b.double()).abs()<=
                abs_tol+rel_tol*b.double().abs()).all()) and bool(b.isfinite().all()))
    parity = all(close(v,fixture["autodiff"][k],atol,rtol) for k,v in exact.items())
    parity = parity and all(close(fast[k],ref[k],atol,rtol) for k in ("u2","dot"))
    dp = fixture["native_dp"]
    dc,da = dp.double().unbind(-1)
    q = (dc[:,None]*wu.to(dp.dtype).double()+da[:,None]*wg.to(dp.dtype).double())*gain.double()
    u = inv*q-(inv**3)*(q*x.double()).mean(1,keepdim=True)*x.double()
    native = close(u,fixture["native_u"],native_atol,native_rtol)
    for key,truth in (("native_b",b),("signed",-s*b),("native_u",exact["u"])):
        native = native and close(fixture[key],truth,native_atol,native_rtol)
    return dict(independent=True,autodiff=parity,native_envelope=native,
                calibration="within" if parity and native else "outside",
                max_gram_error=(ref["u2"]-fast["u2"]).abs().max())

