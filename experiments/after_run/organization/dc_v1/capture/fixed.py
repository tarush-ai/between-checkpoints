"""Read-only evaluation on Wk. Fixed-site FP32 SDPA, no dense token × vocabulary plane."""
import torch as t
import torch.nn.functional as F

from .layout import require, pin, digest
from .observer import cuda
from .credit import endpoint


KEYS = ("evidence","competitor","previous","first")


def bits(a,b):
    return (a.dtype==b.dtype and a.shape==b.shape and
            t.equal(a.contiguous().view(t.uint8),b.contiguous().view(t.uint8)))


def validate(s, bank):
    """05 legacy.bind and banks.training_view, plus sealed lottery from 01."""
    old,new = bank["legacy"],bank.get("dense")
    require(digest(bank)==s["bank"] and old["bank_id"]==digest({k:v for k,v in old.items()
            if k!="bank_id"}) and old["bank"]=="legacy-v3" and old["products"]==240
            and old["model"]["tokenizer_sha"]==s["tokenizer"] and old["padded"]==37
            and old["unsupported"]==list(range(160,192)), "fixed bank identity")
    rows = old["rows"]
    model = old["model"]
    d = s["dims"]
    require((model["layers"],model["width"],model["units"],model["heads"])==
            (d["layers"],d["width"],d["product"],d["heads"]) and
            model["vocab_size"]==s["tokens"],"bank model")
    require(len(rows)==248 and all(i==r["row"] and len(r["token_ids"])==r["length"]
            and r["placeholder"]==(160<=i<192) and
            all(type(x) is int and 0<=x<s["tokens"] for x in (*r["token_ids"],*r.get("options",())))
            for i,r in enumerate(rows)), "legacy order")
    require(len(bank["placeholder_options"])==32 and all(len(pair)==2 and
            all(type(x) is int and 0<=x<s["tokens"] for x in pair)
            for pair in bank["placeholder_options"]), "historical physical slot options")
    if s["q30"]==32 or s["credit"]:
        for i in range(64,128,2):
            a,b = rows[i:i+2]
            q = a["score_q"]
            require(a["score_prefix"]==b["score_prefix"]==i and b["score_q"]==q and
                    a["token_ids"][:q+1]==b["token_ids"][:q+1] and a["options"]==b["options"],
                    "nonidentical credit prefix")
    if s["recipe"]=="extended":
        require(pin(new["bank_id"]) and new["bank_id"]!=old["bank_id"] and
                new["dictionary"]==digest([old["model"],s["readers"]]) and
                new["layout"]["padded"]==128 and len(new["rows"])==32 and
                len(set(r["row_id"] for r in new["rows"]))==32, "dense bank identity")
        for r in new["rows"]:
            require(len(r["token_ids"])==r["valid_length"]<=128 and
                    all(type(x) is int and 0<=x<s["tokens"] for x in r["token_ids"]) and
                    set(r["key_positions"])==set(KEYS) and all(
                        x is None or type(x) is int and 0<=x<=r["score_q"]
                        for x in r["key_positions"].values()) and
                    0 <= r["score_q"] < r["valid_length"] and len(r["paths"])==2 and
                    all(len(p)==1 and p[0] in s["readers"] for p in r["paths"])
                    and r["gold"] in (0,1), "unavailable dense answer")
        require(all(x in s["readers"] for r in rows[64:] if not r["placeholder"]
                    for x in r["options"]), "missing historical reader")
        ports = bank["ports"]
        require(len(ports)==2 and {p["scope"] for p in ports}=={"single","distinct"}
                and len({p["arm"] for p in ports})==2 and all(
                0<=p["row"]<64 and 0<=p["arm"]<5 and pin(p["lottery"]) and
                pin(p["treatment"]) for p in ports), "paired sites")
    return rows


def tensor(x,device,dtype=t.long):
    return t.tensor(x,device=device,dtype=dtype)


def rms(x,d):
    return x*t.rsqrt(x.square().mean(-1,keepdim=True)+d["epsilon"])


def layers(w,d,ids):
    x = w["wte.weight"][ids]
    n,length,width = x.shape
    h,a = d["heads"],d["head_width"]
    pos = t.arange(length,device=x.device,dtype=x.dtype)
    freq = 1./(d["base"]**(t.arange(0,a,2,device=x.device,dtype=x.dtype)/a))
    phase = t.outer(pos,freq).repeat(1,2)
    cos,sin = phase.cos(),phase.sin()

    def rotate(z):
        l,r = z.chunk(2,-1)
        return z*cos+t.cat((-r,l),-1)*sin

    for i in range(d["layers"]):
        def W(name):
            return w[f"blocks.{i}.{name}.weight"]
        proj = F.linear(rms(x,d)*W("attn_norm"),W("att_proj"))
        q,k,v = [z.view(n,length,h,a).transpose(1,2) for z in proj.chunk(3,-1)]
        q,k = rotate(q),rotate(k)
        z = F.scaled_dot_product_attention(q,k,v,is_causal=True)
        before = x+F.linear(z.transpose(1,2).contiguous().view(n,length,width),W("attn_out"))
        up,gate = F.linear(rms(before,d)*W("ff_norm"),W("ff_proj")).chunk(2,-1)
        product = F.silu(gate)*up
        x = before+F.linear(product,W("ff_out"))
        yield x,before,up,gate,product,q,k


def edge(q,k,query,keys):
    """One score position per example. Missing keys (-1) have no probability mass."""
    rows = t.arange(len(q),device=q.device)
    require(((keys>=-1)&(keys<=query[:,None])).all(), "future attention key")
    logits = (q.transpose(1,2)[rows,query][:,:,None]*k).sum(-1)/(q.size(-1)**.5)
    prob = logits.masked_fill(t.arange(k.size(2),device=q.device)>query[:,None,None],-t.inf).softmax(-1)
    return prob.gather(2,keys[:,None].expand(-1,q.size(1),-1).clamp_min(0)).masked_fill(
        keys[:,None]<0,0)


def vocabulary(h,head,valid,labels):
    """02 full-logit calibration view for explicitly selected rows only."""
    cuda(h,head,valid,labels)
    require(h.ndim==2 and 0<len(h)<=248 and head.dtype==h.dtype==t.float32
            and valid.shape==(len(head),) and valid.dtype==t.bool and labels.shape==(len(h),2)
            and labels.dtype==t.long and (labels>=0).all() and (labels<len(head)).all()
            and valid[labels].all() and (labels[:,0]!=labels[:,1]).all(), "logit support")
    logits = F.linear(h,head)
    masked = logits.masked_fill(~valid,-t.inf)
    a,b = logits.gather(1,labels).T
    logZ = masked.logsumexp(1)
    logp = masked-logZ[:,None]
    p = logp.exp()
    entropy = -(p*logp.masked_fill(~valid,0)).sum(1)
    mass = p.gather(1,labels).sum(1)
    others = masked.scatter(1,labels,-t.inf)
    ids = others.argsort(dim=1,descending=True,stable=True)[:,:32]
    top = others.gather(1,ids)
    require(top.isfinite().all(), "alternative support")
    return dict(logits=logits,logp=logp,top_ids=ids.int(),top_logits=top,
                readout=t.stack((a,b,logZ,a-logZ,a-b,entropy,mass,top[:,0]),1))


def dense(w,d,rows,out):
    device = w["wte.weight"].device
    pos = tensor([r["score_q"] for r in rows],device)
    labels = tensor([[r["paths"][j][0] for j in (r["gold"],1-r["gold"])] for r in rows],device)
    ids = tensor([r["token_ids"]+[0]*(128-r["valid_length"]) for r in rows],device)
    key = [[r["key_positions"][name] for name in KEYS] for r in rows]
    keys = tensor([[k if k is not None else -1 for k in row] for row in key],device)
    out["key_alias"] = tensor([[row.index(k) if k is not None and k in row[:i] else -1
                                for i,k in enumerate(row)] for row in key],device,t.int32)
    out["key_valid"] = keys>=0
    ar = t.arange(len(ids),device=device)
    products,edges = [],[]
    for x,_,_,_,a,q,k in layers(w,d,ids):
        products.append(a[ar,pos])
        edges.append(edge(q,k,pos,keys).bfloat16())
    h = rms(x[ar,pos],d)*w["ln_f.weight"]
    result = vocabulary(h,w["ff_out.weight"],out["softmax_mask"],labels)
    out.update(new_product=t.stack(products,1),new_H=h,new_edges=t.stack(edges,1))
    for name in ("top_ids","top_logits","readout"):
        out[name] = result[name]
    return labels


def summaries(a):
    return t.stack([t.stack((half.mean((0,1)),half.abs().amax((0,1)),
                             (half>0).float().mean((0,1)))) for half in a.chunk(2)])


def prefixes(rows, ids, q, count):
    """The token after the score may differ. Causal input, position and padding must agree."""
    rows = rows[64:128]
    alias = list(range(64)) if count==64 else [(r["score_prefix"]-64)//2 for r in rows]
    require(len(set(alias))==count and all(0<=j<count for j in alias), "lexical alias")
    ix = tensor(alias,ids.device)
    if count==32:
        left,right = rows[::2],rows[1::2]
        require(all(a["padded"]==b["padded"] and a["length"]==b["length"]
                    and a["score_q"]==b["score_q"] and a["options"]==b["options"]
                    for a,b in zip(left,right)), "lexical padding or orientation")
        masks = t.arange(ids.size(1),device=ids.device)<=q[:,None]
        x = ids.masked_fill(~masks,0)
        require(t.equal(x,x[::2][ix]) and t.equal(q,q[::2][ix]), "lexical prefix mismatch")
    return ix


def legacy(w,s,rows,out,placeholder_options):
    d = s["dims"]
    head = w["ff_out.weight"]
    device = head.device
    ar = t.arange(len(rows),device=device)
    ids = tensor([r["token_ids"]+[0]*(r["padded"]-r["length"]) for r in rows],device)
    score = tensor([r["length"]-1 if r["placeholder"] else r["score_q"] for r in rows],device)
    query = tensor([r["product_q"][0] if r["product_q"] else r["length"]-1 for r in rows],device)
    b, c, lex = slice(128,160),slice(192,224),slice(64,128)
    bkeys,ckeys = [tensor([r["keys"] for r in rows[sl]],device) for sl in (b,c)]
    bind = tensor([r["product_q"][1] for r in rows[b]],device)
    # Canonical 240 order N,L,B,C,key,evidence (quartet then evidence slot).
    sent = [(i,r["product_q"][0]) for i,r in enumerate(rows) if r["product_q"]]
    sent += [(i,rows[i]["product_q"][1]) for i in range(b.start,b.stop)]
    sent += [(i,j) for i in range(b.start,b.stop,4) for j in rows[i]["keys"]]
    require(len(sent)==240, "meaningful site count")
    if s["sentinels"]:
        si,sq = tensor([sent[i] for i in s["sentinels"]],device).T
    if s["q30"] or s["credit"]:
        alias = prefixes(rows,ids[lex],score[lex],s["q30"] or 32)
        if s["q30"]:
            out["lexical_alias"] = alias
    parts = {}
    for x,before,up,gate,a,q,k in layers(w,d,ids):
        def save(name,value,dim=1):
            parts.setdefault((name,dim),[]).append(value)
        v = a[ar[:192],query[:192]]
        save("N",v[:64])
        save("D",v[64:])
        save("C",a[ar[c],query[c]])
        save("key",a[ar[b],bind])
        e = a[ar[b,None],bkeys]
        require(bits(e,e[::4].repeat_interleave(4,0)), "binding alias mismatch")
        save("evidence",e[::4].clone(),2)
        for sl,keys,name in ((b,bkeys,"Bedge"),(c,ckeys,"edges")):
            # Match the legacy prefix softmax length (no padded future keys).
            end = rows[sl.start]["score_q"]+1
            prob = edge(q[sl],k[sl,:,:end],score[sl],keys)
            save(name,prob if sl==b else prob[...,0])
        save("copy_summary",summaries(a[c]))
        save("context_summary",summaries(a[224:,:rows[224]["length"]]))
        if s["sentinels"]:
            sx = before[si,sq]
            save("fixed_gate",gate[si,sq].bfloat16())
            save("fixed_up",up[si,sq].bfloat16())
            save("fixed_x",sx)
            save("fixed_inv",t.rsqrt(sx.square().mean(1)+d["epsilon"]))
        if s["q30"]:
            y = a[ar[lex],score[lex]]
            if s["q30"]==32:
                require(bits(y,y[::2][alias]), "q30 bit mismatch, reprice 64")
                y = y[::2]
            save("lexical_prefix",y)
    for (key,dim),values in parts.items():
        out[key] = t.stack(values,dim)
    norm = lambda z: rms(z,d)*w["ln_f.weight"]
    h = norm(x[ar,score])
    out["H"] = t.cat((h,norm(x[ar[lex],query[lex]])))
    weights = tensor([r["weight"] for r in rows[:64]],device,t.float32)
    out["stats"] = t.stack([t.einsum("i,ijk->jk",weights,v) for v in
                            (out["N"],out["N"].square(),(out["N"]>0).float())])
    options = tensor([placeholder_options[r["row"]-160] if r["placeholder"] else r["options"]
                      for r in rows[64:]],device)
    out["D_valid"] = ar[:128]<96
    physical = F.linear(h[64:192],head)
    a,bval = physical.gather(1,options[:128]).T
    out["scores"] = t.stack((a,bval,physical.logsumexp(1),a-bval),1)
    for name,sl in (("copy",c),("context",slice(224,248))):
        targets,foils = options[sl.start-64:sl.stop-64].T
        out[name+"_margin"] = (h[sl]*(head[targets]-head[foils])).sum(-1)
    clean = F.linear(h[:64],head)
    target = tensor([r["options"][0] for r in rows[:64]],device)
    out["natural"] = clean.log_softmax(1).gather(1,target[:,None])[:,0]
    return clean,target,options


def edits(out, clean, target, bank, arms, state):
    """Consume independent existing interventions. Missing arms never become zero effects."""
    out.update(edit_valid=t.zeros((2,5),device=clean.device,dtype=t.bool),
               copy_edit=clean.new_zeros(5,32),natural_edit=clean.new_zeros(5,64,2))
    if "softmax_mask" in out:
        out.update(port_valid=t.zeros(2,device=clean.device,dtype=t.bool),
                   port_ids=t.full((2,3),-1,device=clean.device,dtype=t.long),
                   port_logits=clean.new_zeros(2,2,clean.size(1)),port_logZ=clean.new_zeros(2,2))
    log = clean.log_softmax(1)
    for arm in arms:
        i = arm["arm"]
        require(0<=i<5 and arm["state"]==state and arm["bank"]==bank["legacy"]["bank_id"]
                and pin(arm["receipt"]) and pin(arm["treatment"]), "edit binding")
        if arm["kind"]=="copy":
            value = arm["margin"]
            cuda(clean,value)
            require(value.shape==(32,) and value.dtype==clean.dtype and not out["edit_valid"][0,i]
                    and bits(arm["baseline"],out["copy_margin"]), "copy comparator")
            out["copy_edit"][i] = value
            out["edit_valid"][0,i] = True
            continue
        value = arm["logits"]
        cuda(value,clean)
        require(arm["kind"]=="natural" and value.dtype==clean.dtype and not out["edit_valid"][1,i]
                and value.shape==clean.shape and bits(arm["baseline"],clean), "natural comparator")
        after = value.log_softmax(1)
        out["natural_edit"][i] = t.stack((after.gather(1,target[:,None])[:,0],
                                          .5*(log.exp()-after.exp()).abs().sum(1)),1)
        out["edit_valid"][1,i] = True
        if "softmax_mask" not in out:
            continue
        for j,p in enumerate(bank["ports"]):
            if p["arm"]!=i or arm["competent"] is not True:
                continue
            require(p["treatment"]==arm["treatment"], "port lottery")
            r = p["row"]
            pair = t.stack((clean[r],value[r]))
            out["port_logits"][j] = pair
            out["port_ids"][j,:2] = tensor([r,i],clean.device)
            out["port_ids"][j,2] = target[r]
            out["port_logZ"][j] = pair.masked_fill(~out["softmax_mask"],-t.inf).logsumexp(1)
            out["port_valid"][j] = True


@t.no_grad()
def acquire(w,s,bank,state,arms=()):
    rows = validate(s,bank)
    require(pin(state) and not t.backends.cuda.matmul.allow_tf32 and not t.is_autocast_enabled()
            and all(p.is_cuda and p.dtype==t.float32 for p in w.values()), "fixed numeric policy")
    head = w["ff_out.weight"]
    out = {}
    clean,target,options = legacy(w,s,rows,out,bank["placeholder_options"])
    if s["readers"]:
        out.update(readers=head[tensor(s["readers"],head.device)],gain=w["ln_f.weight"].clone())
    if s["recipe"]=="extended":
        out["softmax_mask"] = t.arange(len(head),device=head.device)<s["tokens"]
        new_labels = dense(w,s["dims"],bank["dense"]["rows"],out)
    edits(out,clean,target,bank,arms,state)
    current = None
    if s["credit"]:
        # One lexical prefix, then binding, copy, context and the 32 new contrasts.
        ix = t.cat([t.arange(a,b,step,device=head.device)
                    for a,b,step in ((64,128,2),(128,160,1),(192,248,1))])
        h = t.cat((out["H"][ix],out["new_H"]))
        labels = t.cat((options[ix-64],new_labels))
        actual = t.cat((out["scores"][:64:2,3],out["scores"][64:96,3],
                        out["copy_margin"],out["context_margin"],out["readout"][:,4]))
        current = endpoint(head,labels,h,actual,t.ones_like(actual,dtype=t.bool))
    return out,current

