"""Site checks and packet extensions for the fixed panel."""
import torch as t
from joint03 import indices as ar,check,fixture,lexical
from screen import scores,stats
from production import core_capture
from binding import pack_sites,prefixes,LAYOUTS,bits
import oracle

def verify(z,w):
    n=160+LAYOUTS[z["layout"]]
    x=z["ids"]; opt=z["options"]
    check(all(v.is_cuda and v.dtype==t.float32 for v in w.values()) and not t.is_autocast_enabled()
          and not t.backends.cuda.matmul.allow_tf32,"fixed precision")
    check(z["contract"]=="binding-v2" and z["synthetic"]=="O only" and x.is_cuda and
          x.dtype==t.long and opt.is_cuda and opt.dtype==t.long and x.shape==(n,32) and
          z["valid"].shape==x.shape and z["valid"].dtype==t.bool and z["valid"].all(),"wire")
    check(opt.shape==(n-64,2) and (opt[:,0]!=opt[:,1]).all(),"options")
    for v in (x,opt): check(((v>=0)&(v<50280)&(v!=50279)&(v!=1)).all(),"ids")
    o=fixture()
    check(t.equal(x[160:192],o["ids"][160:192]) and
          t.equal(opt[96:128],o["options"][96:128]),"synthetic")
    a,b=lexical(x[64:128:2,:31])
    check(t.equal(a,x[64:128]) and t.equal(b,opt[:64]),"L")
    check(t.equal(z["b_ix"],t.cat([128+ar(32),192+ar(n-192)])) and
          t.equal(z["rows"],t.cat([ar(192),248+ar(n-192)])),"placement")
    check(t.equal(z["q"],31-((ar(n)>=64)&(ar(n)<128)).long()) and
          z["ends"].shape==(n-160,4) and (z["ends"][:,-1]==31).all() and
          (z["ends"]>=0).all() and (z["ends"].diff(dim=1)>0).all(),"positions")
    ix=z["b_ix"]
    m=len(ix)
    prefixes(x[ix],z["ends"])
    check(t.equal(z["axes"],bits(6)[:m]) and t.equal(z["group"],ar(m)//4) and
          t.equal(z["representative"],(ar(m)//4)*4),"row grouping")
    s,d,o,a,r,k=z["axes"].T
    g=a^k^(o*r)
    v=x[ix].gather(1,z["ends"][:,:2])
    check(t.equal(g,z["gold"]) and t.equal(v[ar(m),k^((1-r)*o)],opt[ix-64,g]),"orientation")
    check(t.equal(v.sort(1).values,opt[ix-64].sort(1).values),"value pair")
    p=z["weight"]
    check(p.shape==(64,) and (p>0).all() and (p.sum()-1).abs()<1e-6,"N weight")

def gather(product,loc,ends):
    return product[loc[:,None],ends]

def extend_sites(base,z,products):
    ix=z["b_ix"]
    check(z["valid"][ix].all() and t.equal(z["axes"],bits(6)[:len(ix)]) and
          t.equal(z["representative"],(ar(len(ix))//4)*4),"alias mask and template")
    u=pack_sites(products,z["layout"],z["ids"][ix],z["ends"])
    decision=base["D"][64:96]
    if "B1" in base: decision=t.cat((decision,base["B1"]))
    check(t.equal(u.pop("decision").view(t.int32),decision.contiguous().view(t.int32)),"site coherence")
    base.update(u)

@t.no_grad()
def fixed_v2(w,core,z,mode="singleton"):
    """Verify sealed panel hash and verify(z,w) BEFORE admission. Time after verification."""
    x=z["ids"]; n=len(x)
    chunks={"singleton":[1]*n,"one":[n],"two":[64,n-64]}[mode]
    old,base=core_capture(w,core)
    hidden=[]; products=[]; extras=[]
    first=0
    for count in chunks:
        sl=slice(first,first+count)
        loc=z["b_ix"][(z["b_ix"]>=first)&(z["b_ix"]<first+count)]-first
        if len(loc):
            ix=loc+first
            ends=z["ends"][t.where(ix>=192,ix-160,ix-128)]
        y=w["wte.weight"][x[sl]]
        vec=[]; block=[]
        for layer in range(16):
            y,v,_,_,_,_,_=oracle.block(w,layer,y,record=True)
            vec.append(v[:,31].clone())
            if len(loc) and z["layout"].endswith("sites"):
                block.append(gather(v,loc,ends))
        if block: extras.append(t.stack(block,2))
        hidden.append(oracle.rms(y[ar(count),z["q"][sl]])*w["ln_f.weight"])
        products.append(t.stack(vec,1))
        first+=count
    a=t.cat(products)
    s=scores(w,t.cat(hidden)[64:],z["options"])
    base.update(N=a[:64].contiguous(),stats=stats(a[:64],z["weight"]),
                D=a[64:192].contiguous(),scores=s[:128].contiguous())
    if n>192: base.update(B1=a[192:].contiguous(),scores1=s[128:].contiguous())
    if extras: extend_sites(base,z,t.cat(extras))
    check(all(v.dtype==t.float32 and t.isfinite(v).all() for v in [old,*base.values()]),"fixed values")
    return old,base

def append_views(p):
    """After the entire old prefix including C and edges. No Python object byte estimates."""
    for name in ("B1","scores1","key","evidence"):
        if name in p: yield name,p[name].contiguous().view(t.uint8).flatten()

def wire_v2(packet,layout):
    check(layout in LAYOUTS,"unknown layout")
    from production import wire_parts
    parts=wire_parts(packet)
    p=packet["P"]
    if p is None: return parts
    if LAYOUTS[layout]==64:
        for k,shape in (("B1",(32,16,1536)),("scores1",(32,4))):
            check(p[k].is_cuda and p[k].dtype==t.float32 and p[k].shape==shape,"expanded wire shape")
    if layout.endswith("sites"):
        n=LAYOUTS[layout]
        for k,shape in (("key",(n,16,1536)),("evidence",(n//4,2,16,1536))):
            check(p[k].is_cuda and p[k].dtype==t.float32 and p[k].shape==shape,"wire shape")
    extra=list(append_views(p))
    expected={"X32":[],"X32sites":["key","evidence"],"X64":["B1","scores1"],"X64sites":["B1","scores1","key","evidence"]}[layout]
    check([k for k,v in extra]==expected,"missing or excess slots")
    check(sum(v.numel() for k,v in extra)=={"X32":0,"X32sites":4718592,"X64":3146240,"X64sites":12583424}[layout],
          "extension bytes")
    return parts+extra
