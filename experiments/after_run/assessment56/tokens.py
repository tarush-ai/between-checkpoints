"""Parallel CUDA BPE for staged NFC prompt strings. Padded rows, no EOS."""
from lib import *
model=src('tok')['model'];d=model['vocab']
btab=list(range(33,127))+list(range(161,173))+list(range(174,256))
raw={b:chr(b) for b in btab}
for j,b in enumerate(i for i in range(256) if i not in btab):raw[b]=chr(256+j)
byteid=I([d.get(raw[b],-1) for b in range(256)])
pairs=I([[d[a],d[b],d[a+b]] for a,b in model['merges']])
keys,order=(pairs[:,0]*65536+pairs[:,1]).sort()
assert (keys.diff()>0).all()
def enc(rows):
    # Construct byte records, then mark the tokenizer boundaries on device.
    strings=[s.encode('utf8') for s in rows]
    width=max(map(len,strings))+1
    buf=bytearray(b''.join(v.ljust(width,b'\0') for v in strings))
    B=t.frombuffer(buf,dtype=t.uint8).cuda().view(-1,width).long()
    valid=B!=0
    letters=((B>=65)&(B<=90))|((B>=97)&(B<=122))|(B>=128)
    cls=t.where(letters,1,t.where((B>=48)&(B<=57),2,t.where((B==32)|(B==10)|(B==9),3,4)))
    after=lambda z:z.roll(-1,1)
    join=(after(cls)==cls)&(cls!=3)|(B==32)&(after(cls)!=3)
    for suffix in ("s","t","re","ve","m","ll","d"):
        pos=B==39
        for i,b in enumerate(suffix.encode()):pos&=B.roll(-1-i,1)==b
        join[pos.roll(-1,1)]=False
        for i in range(len(suffix)):join[pos.roll(i,1)]=True
        join[pos.roll(len(suffix),1)]=False
    part=(~join).long().cumsum(1).roll(1,1)
    part[:,0]=0
    ids=byteid[B];assert (ids[valid]>=0).all();counts=valid.sum(1)
    assert counts.min()>0
    col=A(width);R=A(len(B))
    for it in range(width):
        key=ids*65536+after(ids)
        where=t.searchsorted(keys,key).clamp_max(len(keys)-1)
        available=(keys[where]==key)&(part==after(part))&(col<counts[:,None]-1)
        rank=order[where].masked_fill(~available,len(keys))
        best,at=rank.min(1)
        do=best<len(keys)
        if not do.any():break
        ids[R[do],at[do]]=pairs[best[do],2]
        shift=(col+(do[:,None]&(col>at[:,None])).long()).clamp_max(width-1)
        ids=ids.gather(1,shift);part=part.gather(1,shift);counts-=do.long()
    return ids.masked_fill(col>=counts[:,None],0)[:,:int(counts.max())],counts
def encode(rows):
    unique=list(dict.fromkeys(rows))
    loc={s:j for j,s in enumerate(unique)}
    ids,length=enc(unique)
    idx=I([loc[s] for s in rows])
    return ids[idx],length[idx]
def last(w,x,n):
    return forward(w,x)[A(len(n)),n-1]
def prepared(rows):
    # (prompt, [answer strings without leading space])
    b,n=encode([s for s,_ in rows])
    choices=[(i,j,' '+v) for i,(_,vs) in enumerate(rows) for j,v in enumerate(vs)]
    z,m=encode([s for _,_,s in choices])
    line=I([i for i,j,s in choices]);index=I([j for i,j,s in choices])
    x=F.pad(b[line],(0,z.shape[1]))
    x.scatter_(1,n[line,None]+A(z.size(1)),z)
    r,c=(A(z.size(1))<m[:,None]).nonzero(as_tuple=True)
    return x[:,:int((n[line]+m).max())],line,index,n[line],z,m,r,c
def scores(w,data,bypass=-1,width=256):
    ids,line,index,n,z,m,r,c=data
    vals=[];tops=[];starts=[]
    for lo in range(0,len(ids),width):
        B=ids[lo:lo+width]
        sel=(r>=lo)&(r<lo+len(B))
        i=r[sel];j=c[sel]
        x=w['wte.weight'][B]
        for l in range(16):
            if l!=bypass:x=oracle.block(w,l,x)
        hidden=x[i-lo,n[i]+j-1]
        p=logits(w,hidden).log_softmax(-1)
        vals.append(p[A(len(p)),z[i,j]])
        tops.append(p.argmax(-1))
        starts.append(hidden[j==0])
    ll=t.zeros_like(z,dtype=t.double)
    ll[r,c]=t.cat(vals).double()
    exact=t.zeros_like(z,dtype=t.bool)
    exact[r,c]=t.cat(tops)==z[r,c]
    return ll.sum(1),exact.sum(1)==m,t.cat(starts)
def quickstart():
    cases=['The',' is',' are',' an',' the',' and',' was',' were',' city',' A',' B','.',',','\n']
    x,n=enc(cases)
    assert (n==1).all() and (x[:,0]==I([d[s.replace(' ','Ġ').replace('\n','Ċ')] for s in cases])).all()
quickstart()
