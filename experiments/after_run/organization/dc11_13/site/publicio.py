from pathlib import Path
import hashlib,json,os,re,time,urllib.request,urllib.parse
import torch as t
from experiments.after_run.organization.dc_v1.transfer import banks
import bpe
from experiments.after_run.organization.dc_v1.transfer.core import digest
sha=lambda b:hashlib.sha256(b).hexdigest()

def admitted():
    return [json.loads(x) for x in Path(__file__).with_name("pins.csv").read_text().splitlines()]

def body(r,kind):
    import historical as h
    assert r in admitted()
    pin=r[kind]
    f,verified=h.inputs[pin]
    assert pin==verified
    n=os.fstat(f).st_size
    value=os.pread(f,n,0)
    if kind=="sha":assert n==r["size"] and sha(value)==pin
    else:assert hashlib.sha1(("blob %d"%n).encode()+bytes(1)+value).hexdigest()==pin
    return value

def load(r,n):
    from math import prod
    data=body(r,"sha")
    header=int.from_bytes(data[:8],"little")
    assert 0<header<10**6
    fields=json.loads(data[8:8+header])
    raw=t.frombuffer(bytearray(data[8+header:]),dtype=t.uint8).to("cuda")
    spans=[]
    w={}
    for name,row in fields.items():
        if name=="__metadata__":continue
        assert name.startswith("model.transformer.") and row["dtype"]=="F32"
        lo,hi=row["data_offsets"]
        assert hi-lo==4*prod(row["shape"])
        spans.append((lo,hi))
        w[name.split("model.transformer.",1)[1]]=raw[lo:hi].view(t.float32).reshape(row["shape"])
    spans.sort()
    assert spans[0][0]==0 and all(a[1]==b[0] for a,b in zip(spans,spans[1:])) and spans[-1][1]==len(raw)
    assert raw.view(t.float32).isfinite().all()
    width,units=n["width"],n["units"]
    shapes={"ln_f.weight":(width,),"ff_out.weight":(50304,width),"wte.weight":(50304,width)}
    for i in range(n["layers"]):
        for k,shape in (("attn_norm",(width,)),("ff_norm",(width,)),("att_proj",(3*width,width)),
                        ("attn_out",(width,width)),("ff_proj",(2*units,width)),("ff_out",(width,units))):
            shapes[f"blocks.{i}.{k}.weight"]=shape
    assert shapes=={k:tuple(v.shape) for k,v in w.items()},"unrecognized architecture"
    for k in ("ff_out.weight","wte.weight"):
        assert w[k].shape==(50304,n["width"])
        w[k]=w[k][:n["vocab_size"]]
    return w

def spec(rev):
    raw=body(rev,"tokenizer")
    cfg=json.loads(body(rev,"config"))
    tok=json.loads(raw)
    lex=tok["model"]
    voc=lex["vocab"]
    dim=cfg.get("hidden_size",cfg.get("d_model"))
    layers=cfg.get("num_hidden_layers",cfg.get("n_layers"))
    heads=cfg.get("num_attention_heads",cfg.get("n_heads"))
    print("CONFIG",rev["model"],dim,layers,heads,lex["type"],len(voc),len(tok["added_tokens"]),cfg.get("vocab_size"),flush=True)
    assert (layers,dim)=={"60M":(16,384),"90M":(16,528),"150M":(12,768)}[rev["model"]] and heads==12
    assert lex["type"]=="BPE"
    assert cfg.get("rope",True) and not cfg.get("weight_tying",False)
    assert cfg.get("rope_theta",10000)==10000 and cfg.get("layer_norm_eps",1e-6)==1e-6
    assert cfg.get("n_kv_heads") in (None,heads) and not cfg.get("include_bias",False)
    assert cfg.get("activation_type","swiglu").lower()=="swiglu"
    ids=set(voc.values())|{r["id"] for r in tok["added_tokens"]}
    assert ids==set(range(50280)),(len(ids),max(ids))
    return dict(tokenizer_sha=sha(raw),vocab_sha=digest(voc),vocab_size=len(ids),
                context=2048,layers=layers,width=dim,units=dim*4,heads=heads,mlp="swiglu",positions="rope"),lex

def compile_texts(texts,lex):
    # Pinned ASCII subset. Every token must reconstruct the original bytes.
    assert all(re.fullmatch(r"[A-Za-z .,?!]+",s) and "  " not in s for s in texts)
    if isinstance(lex["merges"][0],str):
        lex=dict(lex,merges=[p.split(" ") for p in lex["merges"]])
    bpe.lexmodel=lex
    bpe.ar=lambda n:t.arange(n,device="cuda")
    bpe.t=t
    bpe.T=lambda x,d:t.tensor(x,device="cuda",dtype=d)
    ids,n=bpe.tokenizer()(texts)
    vocab={i:k.replace("Ġ"," ") for k,i in lex["vocab"].items()}
    result={}
    for text,row,size in zip(texts,ids.tolist(),n.tolist()):
        row=row[:size]
        decoded="".join(vocab[k] for k in row)
        assert decoded==text
        result[text]=row
    return result

