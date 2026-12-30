"""Pre-forward draw and compact native observations. No shared training RNG."""
import torch as t

from .layout import require
from .observer import cuda


def _draw(mask, k, rng):
    ranks = t.randperm(mask.numel(), device=mask.device, generator=rng)
    loc = ranks.masked_fill(~mask.flatten(), mask.numel()).topk(k, largest=False).indices
    valid = mask.flatten()[loc]
    return loc, valid, mask.sum(), valid.sum()


@t.no_grad()
def draw(spec, k, *, tokens, mask, rows, permitted, prior, prior_state, cursor, prior_id):
    """prior is an independently frozen, pre-forward stratification, -1 outside."""
    cuda(tokens,mask,rows,permitted,prior)
    d = spec["dims"]
    r, n = d["rows"], d["length"]
    require(tokens.shape == mask.shape == permitted.shape == prior.shape == (r,n)
            and rows.shape == (r,3) and rows.dtype == tokens.dtype == prior.dtype == t.long
            and mask.dtype == permitted.dtype == t.bool and not mask[:,-1].any()
            and (tokens >= 0).all() and (tokens < spec["tokens"]).all()
            and (rows >= 0).all() and t.equal(rows[:,2], t.arange(cursor,cursor+r,device=rows.device))
            and 0 <= prior_state < k and prior_id == spec["selection"], "batch provenance")
    # A protected use can still contribute to E. Require permission for every observed use.
    require(permitted.all(), "reserve in whole-batch capture")
    gen = t.Generator(device=mask.device).manual_seed(spec["sample_seed"]+10_000_000+k)
    ranks = t.stack([t.randperm(n,device=mask.device,generator=gen) for _ in range(r)])
    col = ranks.masked_fill(~mask,n).argmin(1)
    row = t.arange(r,device=mask.device)
    valid = mask.any(1)
    slots = t.stack((col.masked_fill(~valid,-1),mask.sum(1),valid.long(),
                     tokens[row,col].masked_fill(~valid,-1),
                     tokens[row,col+1].masked_fill(~valid,-1)),1)
    counts = mask.view(2,-1).sum(1)
    out = dict(tokens=tokens.int(), M=mask.clone(), rows=rows.clone(), slots=slots,
               counts=t.stack((t.full_like(counts,r*n//2),counts),1))
    if spec["recipe"] == "core":
        return out
    entries, validity, probs, sizes = [], [], [], []
    for source, capacity in enumerate((8,4)):
        for half in (0,1):
            lo, hi = half*r//2, (half+1)*r//2
            # A prior-marked context use need not itself predict a supervised label.
            frame = prior[lo:hi]>=0 if source else mask[lo:hi]
            loc, ok, N, m = _draw(frame,capacity,gen)
            y = lo+loc//n
            x = loc % n
            def take(v):
                return v.masked_fill(~ok,-1)
            entries.append(t.stack((t.full_like(x,half),take(y),take(x),N.expand_as(x),
                                    m.expand_as(x),t.full_like(x,source),take(tokens[y,x]),
                                    take(tokens[y,(x+1).clamp_max(n-1)]).masked_fill(~mask[y,x],-1),
                                    take(((col[y]==x)&valid[y]).long()),
                                    take(prior[y,x])),1))
            validity.append(ok)
            sizes.append(t.stack((N,m)))
            probs.append(ok.double()*m/N.clamp_min(1))
    uses, ok = t.cat(entries), t.cat(validity)
    where = uses[:,1]*n+uses[:,2]
    out.update(uses=uses, use_valid=ok, inclusion=t.cat(probs),
               overlap=(where[:,None]==where[None,:]) & ok[:,None] & ok[None,:],
               draw_counts=t.stack(sizes).view(2,2,2))
    return out


class Samples:
    """Own the selected values even when the model reuses or frees its storage."""
    def __init__(self, spec, fields):
        self.out = fields
        self.plus = "uses" in fields
        d = spec["dims"]
        self.eps = d["epsilon"]
        self.n = d["product"]
        self.w = d["width"]
        self.length = d["length"]
        self.layers = d["layers"]
        self.seen = set()
        self.device = fields["M"].device
        self.out["F"] = t.empty((d["rows"],self.layers,self.n), device=self.device,dtype=t.float32)
        if self.plus:
            for name in ("x","g","gate","up","b","product","inv"):
                shape = (24,self.layers)
                if name != "inv":
                    shape += (self.w if name in ("x","g") else self.n,)
                dt = t.bfloat16 if name in ("product","gate","up") else t.float32
                self.out[name] = t.zeros(shape, device=self.device, dtype=dt)

    @t.no_grad()
    def take(self, name, layer, first, a, already_sampled=False):
        if not self.plus and name != "product":
            return
        key = (name,layer,first)
        native = name in ("gate","up","product","b")
        require(key not in self.seen and a.device == self.device and a.ndim == 3
                and a.shape[1:] == (self.length,self.n if native else self.w)
                and a.dtype == (t.bfloat16 if native else t.float32), "use phase/dtype " + name)
        self.seen.add(key)
        end = first+len(a)
        if name == "product":
            loc = self.out["slots"][first:end,0]
            values = a[t.arange(len(a),device=self.device),loc.clamp_min(0)].float()
            values.view(t.int32).masked_fill_((loc<0)[:,None],0x7fc00000)
            self.out["F"][first:end,layer].copy_(values)
        if self.plus and not already_sampled:
            row, pos = self.out["uses"][:,1:3].T
            live = (row>=first) & (row<end)
            v = a[(row-first).clamp(0,len(a)-1),pos.clamp_min(0)]
            dest = self.out[name][:,layer]
            dest.copy_(t.where(live[:,None],v.to(dest.dtype),dest))
            if name == "x":
                inv = t.rsqrt(v.float().square().mean(1)+self.eps)
                dest = self.out["inv"][:,layer]
                dest.copy_(t.where(live,inv,dest))


@t.no_grad()
def cohort(permitted,external,seed):
    """Pre-run CUDA draw. Return flat addresses and conditional probabilities to 01."""
    cuda(permitted,external)
    require(permitted.ndim==2 and permitted.dtype==t.bool and external.shape==(16,)
            and external.dtype==t.long and type(seed) is int and 0<=seed<2**60,
            "candidate roster")
    layers,width = permitted.shape
    eligible = permitted.flatten().clone()
    require(((external>=-1)&(external<eligible.numel())).all(), "external address")
    addresses,probabilities,labels = [],[],[]
    def choose(frame,k,stream,label):
        rng = t.Generator(device=eligible.device).manual_seed(seed+stream)
        loc,valid,total,_ = _draw(frame,k,rng)
        require(valid.all(),"insufficient permitted addresses")
        addresses.append(loc)
        probabilities.append((k/total.double()).expand_as(loc))
        labels.extend([label]*k)
        eligible[loc] = False
    layer = t.arange(layers,device=eligible.device).repeat_interleave(width)
    for group,k in enumerate((11,10,11)):
        choose(eligible & (3*layer//layers==group),k,group,"stratified")
    for j,idx in enumerate(external):
        if idx>=0 and eligible[idx]:
            addresses.append(idx.reshape(1))
            labels.append("external")
            probabilities.append(t.ones(1,device=eligible.device,dtype=t.float64))
            eligible[idx] = False
        else:
            choose(eligible.clone(),1,3+j,"fallback")
    choose(eligible.clone(),16,19,"audit")
    return dict(flat=t.cat(addresses),conditional=t.cat(probabilities),origin=labels,seed=seed)

