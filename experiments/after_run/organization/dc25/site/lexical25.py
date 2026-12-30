from common11 import *
A=ar
def I(x):return T(x,t.long)
F=t.nn.functional
src=h.doc
sha=h.sha
TOKENS=((253,285),(380,432),(281,273),(936,3212))
WORDS=((' the',' and'),(' The',' from'),(' to',' of'),('to',' behind'))
def pick(n,k,*tag):
    z=json.dumps([261224431,*tag],separators=(',',':')).encode()
    return at(n,int(sha(z)[:15],16))[:k]
model=src('tok')['model'];d=model['vocab']
btab=list(range(33,127))+list(range(161,173))+list(range(174,256))
raw={b:chr(b) for b in btab}
for j,b in enumerate(i for i in range(256) if i not in btab):raw[b]=chr(256+j)
byteid=I([d.get(raw[b],-1) for b in range(256)])
pairs=I([[d[a],d[b],d[a+b]] for a,b in model['merges']])
keys,order=(pairs[:,0]*65536+pairs[:,1]).sort()
assert (keys.diff()>0).all()
from urllib.parse import urlsplit
import csv,gzip

def corpus():
    denied=set()
    for name in ('splits','holdout','replacement'):
        for r in csv.DictReader(io.StringIO(h.raw(name).decode())):
            denied.add(r.get('site',r.get('site_sha256')))
    for n in range(10):
        for row in src('deny'+str(n)):
            assert isinstance(row[1],str) and len(row[1])==64
            denied.add(row[1])
    sites={}
    part=[]
    with gzip.GzipFile(fileobj=io.BytesIO(h.raw('c4'))) as f:
        for line,record in enumerate(f):
            row=json.loads(record)
            site=urlsplit(row['url']).hostname
            if not site:continue
            key=sha(site.encode())
            if key in denied:continue
            code=sites.setdefault(key,len(sites))
            part.append((line,code,row['text'].encode()[:4096].ljust(4096,b'\0')))
            if len(part)==768:
                yield part
                part=[]
    if part:yield part

def bpe(b):
    # No multibyte codepoints, apostrophes, bars, tabs or repeated spaces
    # admitted. Letter / digit / other runs each accept one leading space.
    n=(b!=0).sum(1)
    char=((65<=b)&(b<=90))|((97<=b)&(b<=122))
    cl=t.where(char,1,t.where((b>=48)&(b<=57),2,t.where(b==32,3,4)))
    link=(cl==cl.roll(-1,1))|(b==32)
    group=F.pad((~link[:,:-1]).long().cumsum(1),(1,0))
    tok=byteid[b]
    col=A(b.shape[1])
    rr=A(len(b))
    for _ in range(b.shape[1]):
        key=tok*65536+tok.roll(-1,1)
        loc=t.searchsorted(keys,key).clamp_max(len(keys)-1)
        valid=(col<n[:,None]-1)&(group==group.roll(-1,1))&(keys[loc]==key)
        rank=order[loc].masked_fill(~valid,len(keys))
        val,k=rank.min(1)
        take=val<len(keys)
        if not take.any():break
        tok[rr[take],k[take]]=pairs[val[take],2]
        ix=(col+((col>k[:,None])&take[:,None]).long()).clamp_max(len(col)-1)
        tok=tok.gather(1,ix)
        group=group.gather(1,ix)
        n-=take.long()
    return tok.masked_fill(col>=n[:,None],-1),n

def candidates():
    # Byte strings have 192 context bytes and 24 following bytes. Bound the
    # number per document before BPE to avoid a few long sites dominating.
    chunks=[[] for _ in range(8)]
    for block in corpus():
        buf=bytearray(b''.join(r[2] for r in block))
        x=t.frombuffer(buf,dtype=t.uint8).cuda().view(-1,4096).long()
        meta=I([r[:2] for r in block])
        invalid=(x<32)|(x>126)|(x==39)|(x==124)|((x==32)&(x.roll(1,1)==32))
        bad=F.pad(invalid.long().cumsum(1),(1,0))
        for i,word in enumerate(sum(WORDS,())):
            if sum(len(v) for v in chunks[i])>=24000:continue
            ok0=(x.roll(-len(word),1)==32)&(x.roll(1,1)!=32)
            for d,c in enumerate(word.encode()):ok0&=(x.roll(-d,1)==c)
            if i>=6:ok0&=(x.roll(1,1)==45)|(x.roll(1,1)==47)|(x.roll(1,1)==40)
            r,k=ok0.nonzero(as_tuple=True)
            v=(k>=192)&(k+len(word)+24<4096)
            r,k=r[v],k[v]
            v=(bad[r,k+len(word)+24]==bad[r,k-192])
            r,k=r[v],k[v]
            # First eligible occurrence per source document and direction.
            v=F.pad(r.diff()!=0,(1,0),value=True)[:len(r)]
            r,k=r[v],k[v]
            if not len(r):continue
            chunks[i].append(t.cat([meta[r],k[:,None],x[r[:,None],k[:,None]+A(192)-192],
                                  x[r[:,None],k[:,None]+A(24)+len(word)]],1))
    return [t.cat(lane) if lane else I([]).view(0,219) for lane in chunks]

def roundtrip(rows,j):
    found=[]
    for x in rows.split(1024):
        if not len(x):continue
        left=x[:,3:195]
        right=x[:,195:]
        # The two complete prompts must differ at precisely the registered ID.
        lp,n=bpe(left)
        target,nr=bpe(right)
        xx=[]
        keep=(n>=31)&(nr>=2)
        for word,token in zip(WORDS[j],TOKENS[j]):
            z,m=bpe(t.cat([left,I(list(word.encode())).expand(len(x),-1),right],1))
            ix=A(z.shape[1])
            compare=t.where(ix<n[:,None],lp.gather(1,ix.clamp_max(lp.shape[1]-1).expand(len(x),-1)),
                t.where(ix==n[:,None],token,target.gather(1,(ix-n[:,None]-1).clamp(0,23))))
            keep&=(m==n+nr+1)&(z==compare).all(1)
            xx.append(z.gather(1,(n[:,None]+A(33)-31).clamp(0,z.size(1)-1)))
        assert t.equal(xx[0][keep,:31],xx[1][keep,:31])
        assert t.equal(xx[0][keep,32],xx[1][keep,32])
        for lane,ident in zip(xx,TOKENS[j]):assert (lane[keep,31]==ident).all()
        if keep.any():
            # Host identity, exact tokenized input and continuation.
            found.append(t.cat([x[:,:3],xx[0]],1)[keep])
    return t.cat(found) if found else I([]).view(0,36)

def unique(rows):
    if not len(rows):return rows
    # Reject repeated phrase families, then repeated source domains.
    for q in (rows[:,24:34],):
        _,idx=q.unique(dim=0,return_inverse=True)
        first=t.full_like(idx,len(rows)).scatter_reduce_(0,idx,A(len(rows)),'amin')
        rows=rows[first[idx]==A(len(rows))]
    _,idx=rows[:,1].unique(return_inverse=True)
    first=t.full_like(idx,len(rows)).scatter_reduce_(0,idx,A(len(rows)),'amin')
    return rows[first[idx]==A(len(rows))]

def make():
    vocab=src('vocab')
    tok=src('tok')['pre_tokenizer']
    assert tok['type']=='ByteLevel' and not tok['add_prefix_space'] and tok['use_regex']
    assert all(vocab[i]==word for ts,ws in zip(TOKENS,WORDS) for i,word in zip(ts,ws))
    chunks=candidates()
    panels={}
    support={}
    consumed=I([])
    # Reserve the scarcer directions first. L4 reserves only if viable.
    for j in [3,1,2,0]:
        bank=[]
        used=consumed
        for i in (1,0):
            raw=chunks[2*j+i]
            raw=raw[~t.isin(raw[:,1],used)]
            q=unique(roundtrip(raw[pick(len(raw),len(raw),'hosts',j,i)],j))
            bank.append(q)
            used=t.cat([used,q[:640,1]])
        counts=list(map(len,bank))
        if j==3:
            # A raw substring or a naturally occurring next token in isolation
            # is insufficient. Require a naturally attested exact partner
            # (same 31-token prefix AND continuation) on another source domain.
            a,b=bank
            if len(a) and len(b):
                both=t.cat([a,b])
                key=t.cat([both[:,3:34],both[:,35:]],1)
                _,code=key.unique(dim=0,return_inverse=True)
                ia,ib=code[:len(a)],code[len(a):]
                common=t.isin(ia,ib).nonzero().flatten()
                # Assign each context to exactly one direction. Do not use a
                # duplicated prefix to infer mutually contradictory labels.
                order0=common[pick(len(common),len(common),'L4-assign')]
                right=order0[::2]
                ix=ib.argsort()
                bank=[a[order0[1::2]],b[ix[t.searchsorted(ib[ix],ia[right])]]]
            else:bank=[a[:0],b[:0]]
        n=min(map(len,bank))
        support[j]=dict(candidate_counts=counts,common_counts=list(map(len,bank)),eligible=n>=640,
            unit='host domain',identity_q30=True,roundtrip=True,exact_ids=TOKENS[j],
            same_continuation=True,natural_both=(n>=640) if j==3 else None)
        if n<640:continue
        consumed=t.cat([consumed,*[lane[:640,1] for lane in bank]])
        assert len(consumed)==len(consumed.unique())
        z=t.stack([x[:640] for x in reversed(bank)],1).flatten(0,1)
        for part,lo,hi in [('cal',0,512),('test',512,1024),('match',1024,1280)]:
            a=z[lo:hi]
            left=a[:,3:35].clone()
            right=left.clone()
            left[:,-1],right[:,-1]=TOKENS[j]
            panels[j,part]=dict(x=t.cat([left,right]),y=a[:,35],sign=1-2*(A(len(a))%2),
                                foil=None,source=a[:,:3],valid=True)
    return chunks,consumed,support
