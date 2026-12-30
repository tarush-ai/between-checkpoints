"""binding-v2. Public CUDA source. Run only inside a separately released worker."""
import torch as t
from joint03 import check, indices as ar, const
from public_bpe import padded
from challenge import join
from screen import scores
import oracle

def bits(n):
    return (ar(2**n)[:,None] >> ar(n).flip(0)) & 1

def pick(words,i):
    return padded(words)[i]

def lit(s,i):
    return padded([s]).expand(len(i),-1)

def size(x):
    return (x!=0).sum(1)

def seal(enc,x,anchors,opts,gold,limit=64):
    # End byte offsets, exclusive. Negative anchors are absent. No padded forward.
    ids,width=enc.encode_bytes(x)
    n=(ids>=0).sum(1)
    check(((n>0)&(n<=limit)).all(),"context length")
    ix=ar(len(ids))
    end=width.cumsum(1)
    b=t.stack(anchors+[size(x)],1)
    q=(end[:,None,:]<b[:,:,None]).sum(2)
    check(((b<0)|(end.gather(1,q)==b)).all() and (q[:,-1]==n-1).all(),"boundary")
    q=t.where(b<0,-1,q)
    texts=[x]; seq=[ids]; answers=[]
    for y in opts:
        branch=join(x,y)
        z,_=enc.encode_bytes(branch)
        check(((z>=0).sum(1)==n+1).all() and ((z==ids)|(ids<0)).all(),"suffix")
        answers.append(z[ix,n])
        texts.append(branch); seq.append(z)
    enc.witness(t.cat(texts),t.cat(seq))
    options=t.stack(answers,1)
    check((options[:,0]!=options[:,1]).all() and ((gold>=-1)&(gold<2)).all(),"options")
    return dict(utf8=x,ids=ids[:,:limit].contiguous(),valid=ar(limit)[None,:]<n[:,None],
                n=n,ends=q,observed=q>=0,options=options,gold=gold,keyed=gold>=0)

PACKS=[
    ([" Anna"," Jane"],[" tea"," milk"]),
    ([" John"," Paul"],[" red"," blue"]),
    ([" Mary"," Tom"],[" rain"," snow"]),
    ([" David"," James"],[" day"," night"])]
LEADS=["Here is a short list of two people and the words they used in a game last week.",
       "Here are two entries from a simple word game today."]

def core(enc,pack=0):
    f=bits(6)
    s,d,o,a,r,k=f.T
    names,words=PACKS[pack]
    def actor(i): return pick(names,i)
    def value(i): return pick(words,i)
    def entry(i):
        u=join(actor(i),pick([" wrote"," allowed"],d))
        v=join(pick([" The word written by"," The word allowed by"],d),actor(i),lit(" was",s))
        return join(t.where(s[:,None].bool(),v,u),value(i^a))
    e=join(pick(LEADS,s),entry(o))
    h=join(e,lit(".",s),entry(1-o))
    def either(i,x,y): return t.where(i[:,None].bool(),y,x)
    key=either(r,actor(k),pick([" first"," second"],k))
    stem=either(s,either(r,lit(". The word for",s),lit(". The word listed",s)),
                  either(r,lit(". For",s),lit(". The",s)))
    middle=join(h,stem,key)
    tail=either(s,lit(" was",s),either(r,lit(" the word is",s),lit(" listed word is",s)))
    # Named retrieval r=0. List index r=1. Independently reconstruct using slots.
    slot=k^((1-r)*o)
    gold=a^k^(o*r)
    z=seal(enc,join(middle,tail),[size(e),size(h),size(middle)],
           [lit(v,s) for v in words],gold,32)
    expect=const([[21,25,30,31],[17,25,28,31]])[s]
    check(t.equal(z["ends"],expect) and (z["n"]==32).all(),"32-token layout")
    ids=z["ids"]
    check((ids[:,:27].view(16,4,27)==ids[::4,None,:27]).all(),"prefix")
    check((ids[:,31].view(2,32)==ids[::32,31,None]).all(),"shared final")
    check((z["options"]==z["options"][:1]).all(),"option order")
    actual=ids.gather(1,expect[:,:2])
    check((actual[:,0]!=actual[:,1]).all() and
          t.equal(actual[ar(64),slot],z["options"][ar(64),gold]),"slot oracle")
    check(t.unique(ids,dim=0).size(0)==64,"duplicate cell")
    return dict(z,axes=f,pack=pack)

def metrics(y,gold):
    m=y[...,3]
    signed=m*(1-2*gold.clamp_min(0))
    return dict(scores=y,mass=(y[...,:2]-y[...,2:3]).exp(),signed=t.where(gold<0,0,signed),
                keyed=gold>=0,win=(gold>=0)&(signed>0),tie=m==0)

def contrasts(x):
    """[32|64,...] -> [surface,domain,...] for scores or any single product site."""
    check(x.is_cuda and len(x) in (32,64),"binding-v2")
    s,d,o,a,r,k=bits(6)[:len(x)].T
    # Identity and ordinal components projected separately on each query.
    def project(sign,rule):
        v=x*(1-2*sign).to(x.dtype).reshape((-1,)+(1,)*(x.ndim-1))
        return v[r==rule].reshape(-1,2,8,*x.shape[1:]).mean(2)
    name=a^k
    serial=name^o
    nn,ns=project(name,0),project(serial,0)
    sn,ss=project(name,1),project(serial,1)
    return dict(name=nn,index=ss,index_on_name=ns,name_on_index=sn,
                name_conflict=nn-ns,index_conflict=ss-sn,
                first_slot=project(a^o,0),answer_prior=project(a*0,0),
                selectivity=(nn-ns+ss-sn)/2)

@t.no_grad()
def capture(w,z):
    check(not t.backends.cuda.matmul.allow_tf32 and not t.is_autocast_enabled(),"precision")
    acts=[]; rows=[]
    for i,(x,n,ends) in enumerate(zip(z["ids"],z["n"],z["ends"])):
        h,v,_=oracle.teacher(w,x[None,:int(n)],None)
        if "three" in z:
            logits=t.nn.functional.linear(h,w["ff_out.weight"])[0]
            rows.append(t.cat([logits[z["three"][i]],logits.logsumexp(0,keepdim=True)]))
        else:
            rows.append(scores(w,h,z["options"][i:i+1])[0])
        acts.append(v[:,0,ends.clamp_min(0)].transpose(0,1).masked_fill((ends<0)[:,None,None],0))
    y=t.stack(rows); a=t.stack(acts)
    check(t.isfinite(y).all() and t.isfinite(a).all(),"finite")
    if "three" in z:
        g=z["gold3"]; v=y[:,:3]
        margin=v[ar(len(g)),g]-v.masked_fill(ar(3)[None,:]==g[:,None],-t.inf).amax(1)
        return dict(logits=v,lse=y[:,3],mass=(v-y[:,3:]).exp(),margin=margin,win=margin>0,
                    tie=margin==0,product=a)
    return dict(metrics(y,z["gold"]),product=a)

LAYOUTS={"X32":32,"X32sites":32,"X64":64,"X64sites":64}

def prefixes(ids,ends):
    n=len(ids)
    check(n in (32,64) and ids.is_cuda and ids.dtype==t.long and ids.shape==(n,32),"B shape")
    expected=const([[21,25,30,31],[17,25,28,31]])[ar(n)//32]
    check(t.equal(ends,expected),"B read offsets")
    prefix=ids[:,:27].reshape(n//4,4,27)
    check(t.equal(prefix,prefix[:,:1].expand_as(prefix)) and
          t.unique(prefix[:,0],dim=0).size(0)==n//4,"alias inputs")

def pack_sites(a,layout,ids,ends):
    n=LAYOUTS[layout]
    check(a.is_cuda and a.dtype==t.float32 and a.shape==(n,4,16,1536) and
          t.isfinite(a).all(),"site layout")
    out={"decision":a[:,3].contiguous()}
    if layout.endswith("sites"):
        prefixes(ids,ends)
        bits=a[:,:2].contiguous().view(t.int32).view(n//4,4,2,16,1536)
        check(t.equal(bits,bits[:,:1].expand_as(bits)),"alias evidence bit mismatch")
        out.update(key=a[:,2].contiguous(),evidence=a[::4,:2].contiguous())
    return out
