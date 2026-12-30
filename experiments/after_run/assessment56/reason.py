"""Clean long-solution prerequisite only, no generative content exported."""
from tokens import *
rows=[json.loads(s) for s in Path('in_gsm').read_text().splitlines()[:32]]
prefixes=['','Question: Ana has 3 pens and buys 4 more. How many pens?\nAnswer: She has 3 + 4 = 7 pens. #### 7\nQuestion: A box has 6 rows of 5 apples. Sam takes 2. How many remain?\nAnswer: There are 6 * 5 = 30 apples. Subtract 2 to get 28. #### 28\n']
design=[encode([p+'Question: '+r['question']+'\nAnswer:'+("" if p else " Let's think step by step.") for r in rows]) for p in prefixes]
def tab(strings):
    width=max(map(len,strings))
    return t.frombuffer(bytearray(b''.join(s.ljust(width,b'\0') for s in strings)),dtype=t.uint8).cuda().view(-1,width)
reverse={v:b for b,v in raw.items()}
decode=[b'']*50304
for word,i in d.items():
    decode[i]=bytes(reverse[c] for c in word) if all(c in reverse for c in word) else word.encode()
for a in src('tok')['added_tokens']:decode[a['id']]=a['content'].encode()
by=tab(decode)
gold=tab([('#### '+r['answer'].split('#### ')[1].strip()).encode() for r in rows])
@t.no_grad()
def generate(w,pair):
    ids,n=pair
    N,width=ids.shape
    pad=width-n
    tok=ids.gather(1,(A(width)-pad[:,None]).clamp_min(0))
    limit=1152
    r=A(125)+4
    offsets=r[:,None]*A(4)[:,None,None]+A(128)
    valid=(A(128)<r[:,None])
    gen=t.zeros((N,limit+512),device=gpu,dtype=t.long)
    done=t.zeros_like(n);length=t.full_like(n,limit)
    angles=(A(width+limit).float()[:,None]*10000**(-A(16)/16)).repeat(1,2)
    C=angles.cos();S=angles.sin()
    kv=t.empty((16,2,N,12,width+limit,32),device=gpu)
    ix=A(width+limit)
    seq=t.zeros((N,limit*by.size(1)+32),dtype=t.uint8,device=gpu)
    count=t.zeros_like(n)+16
    err=[]
    for step in range(limit):
        y=w['wte.weight'][tok]
        a=width+step;b=a-tok.size(1)
        att=(ix[:a]>=pad[:,None,None,None])&(ix[:a]<=ix[b:a,None])
        # Padded queries attend to themselves only, avoiding all-masked softmax.
        att|=(ix[:a]==ix[b:a,None])
        angle=lambda z:C[b:a]*z+S[b:a]*t.cat([-z[...,16:],z[...,:16]],-1)
        for i,(K,V) in enumerate(kv):
            q,k,v=F.linear(oracle.rms(y)*W(w,i,'attn_norm'),W(w,i,'att_proj')).view(N,-1,3,12,32).transpose(1,3).unbind(2)
            K[:,:,b:a]=angle(k);V[:,:,b:a]=v
            head=F.scaled_dot_product_attention(angle(q),K[:,:,:a],V[:,:,:a],attn_mask=att)
            y=ffn(w,i,y+F.linear(head.transpose(1,2).reshape_as(y),W(w,i,'attn_out')))
        q=logits(w,y[:,-1])
        if step<2:
            ref=t.cat([ids[:1,:n[0]],gen[:1,512:512+step]],1)
            err.append(agree(q[:1],logits(w,forward(w,ref)[:,-1]),.004))
        tok=q.argmax(1,True)
        gen[:,512+step]=tok[:,0]
        z=gen[:,512+step-offsets]
        loop=(((z[:,1:]==z[:,:1])|~valid).all((1,3))&(r*4<=step+1)).any(1)
        bts=by[tok[:,0]]*(done==0)[:,None]
        seq.scatter_(1,count[:,None]+A(bts.size(1)),bts)
        count+=(bts!=0).sum(1)
        nxt=t.zeros_like(n,dtype=t.bool)
        for key in (b'\nQuestion:',b'\nQ:'):
            nxt|=(seq.gather(1,count[:,None]+A(len(key))-len(key))==I(list(key))).all(1)
        stop=t.where(tok[:,0]==50279,1,t.where(loop,2,t.where(nxt,3,0)))
        end=(done==0)&(stop!=0)
        length[end]=step+1;done[end]=stop[end]
        if (done!=0).all():break
    check=seq[:,:int(count.max())+gold.size(1)].unfold(1,gold.size(1),1)
    marker=((check==gold[:,None])|(gold[:,None]==0)).all(-1).any(1)
    return dict(maxerr=max(err),stops=t.bincount(done,minlength=4),n=len(n),maxlen=length.max(),long=(length>1000).sum(),
                marker=marker.sum(),upper=((length>1000)&marker&(done!=2)).sum())
run(lambda k,w:dict(panels=[generate(w,p) for p in design]))
