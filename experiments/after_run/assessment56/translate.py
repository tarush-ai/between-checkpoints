from tokens import *
import re
items=src('items');pairs0=items['translation'];frames=items['frames']
answers=[];rows=[];lens=[]
for j in range(13,77):
    a=pairs0[j]
    for side in [0,1]:
        for f in [side,2+side,16]:
            low=13 if j<45 else 45
            foil=pairs0[low+(j-low+1)%32][1-side]
            rows.append((frames[f].format(a[side]),[a[1-side],a[side],foil]))
            lens.append([a[5-side],a[4+side]])
x,n=encode([s for s,_ in rows])
D=prepared(rows)
L=D[5].view(-1,3)
assert (L[:,:2]==I(lens)).all()
targets=D[4][:,0].view(-1,3)
# Immutable decoded strings for generated token IDs. Match after joining tokens so
# a proper prefix of a longer word cannot count as an exact translation.
reverse={v:b for b,v in raw.items()}
decode=[b'']*50304
for word,i in d.items():
    decode[i]=bytes(reverse[c] for c in word) if all(c in reverse for c in word) else word.encode()
for a in src('tok')['added_tokens']:decode[a['id']]=a['content'].encode()
lower=lambda b:t.where((b>=65)&(b<=90),b+32,b)
def rawtab(values):
    width=max(map(len,values))
    b=bytearray(b''.join(s.ljust(width,b'\0') for s in values))
    return t.frombuffer(b,dtype=t.uint8).cuda().view(-1,width).long()
tab=rawtab(decode)
truth=rawtab([s.encode() for _,words in rows for s in words]).view(len(rows),3,-1)
def exact(g):
    data=tab[g].flatten(1)
    cols=A(data.size(1))
    keys=cols+(data==0)*data.size(1)
    b=lower(data.gather(1,keys.argsort(1)))
    space=(b==32)|((b>=9)&(b<=13))
    j=(~space).long().argmax(1)
    def hits(start):
        letters=((b>=97)&(b<=122))|((b>=128)&(b<192))|(b==195)
        end=((cols>=start[:,None])&~letters).long().argmax(1)
        word=b.gather(1,(start[:,None]+cols[:truth.size(2)]).clamp_max(b.size(1)-1))
        word=word.masked_fill((start[:,None]+cols[:truth.size(2)])>=end[:,None],0)
        return ((word[:,None]==truth).all(2)&((end-start)[:,None]==(truth!=0).sum(2)))
    pre=b[A(len(j)),j]
    quote=((pre==34)|(pre==39)).long()
    quote=t.where((pre==226)&(b[A(len(j)),j+1]==128)&t.isin(b[A(len(j)),j+2],I([152,156])),3,quote)
    quote=t.where((pre==194)&(b[A(len(j)),j+1]==171),2,quote)
    return hits(j),hits(((cols>=(j+quote)[:,None])&~space).long().argmax(1))
meta=T([r[2:] for r in pairs0[13:]])
selected=(meta[:,-1]<.5)&((meta[:,2]-meta[:,3]).abs()<=1)&((meta[:,:2]+1).amax(1)/(meta[:,:2]+1).amin(1)<=10)
def one(k,w):
    base=logits(w,last(w,x,n))
    val=base.gather(1,targets)
    rank=t.stack([1+(base>p[:,None]).sum(1) for p in val.T],1)
    out=[];b=F.pad(x,(0,6))
    for i in range(6):
        z=(logits(w,last(w,b,n+i)) if i else base).argmax(1)
        out.append(z);b[A(len(b)),n+i]=z
    hits,loose=exact(t.stack(out,1))
    lp,seq,_=scores(w,D)
    lp=lp.view(-1,3)
    # Unrestricted first-token rank and complete-string conditional likelihood are separate.
    values=t.stack([hits[:,0],hits[:,1],loose[:,0],loose[:,1],seq.view(-1,3)[:,0],lp[:,0]>lp[:,2],lp[:,0]-lp[:,2],lp[:,0]-lp[:,1],
                    (lp[:,0]/L[:,0]-lp[:,2]/L[:,2]),rank[:,0],rank[:,0]<=10,rank[:,0]<=100,rank[:,1],rank[:,2],L[:,0],L[:,1],L[:,2],
                    (rank[:,0]<rank[:,2]),targets[:,0]==targets[:,2],selected.repeat_interleave(6)],1).view(2,32,2,3,-1)
    results=[]
    for group in values:
        rank_all=group[...,9]
        contrast=group[:,:,:,6]-group[:,:,2:3,6]
        results.append(dict(mean=ci(group,2.04),rank_median=rank_all.quantile(.5,dim=0),rank_quartile=rank_all.quantile(T([.25,.75]).double(),dim=0),
            advantage=ci(contrast[:,:,:2],2.04),prompt=ci(group[:,:,0]-group[:,:,1],2.04),
            counts=(group[...,14]==1).sum(0),matching=group[:,0,0,19].sum(),same_length=(group[...,14]==group[...,16]).sum(0)))
    return dict(summary=results,by_pair=values if k in [0,29052] else [])
run(one)
