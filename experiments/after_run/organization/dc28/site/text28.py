from lab28 import *
import bpe
# Fixed family grammar, paired foil. Prefix variation comes from disjoint prior C4 contexts.
def setup():
    lex=h.doc("tokenizer")["model"]
    if isinstance(lex['merges'][0],str):lex=dict(lex,merges=[p.split(' ') for p in lex['merges']])
    bpe.lexmodel=lex;bpe.ar=ar;bpe.t=t;bpe.T=T
    vocab=lex['vocab']
    enc=bpe.tokenizer()
    recover={i:k.replace("Ġ"," ") for k,i in vocab.items()}
    def token(s):return vocab[s.replace(" ","Ġ")]
    def encode(texts):
        ids,n=enc(texts)
        # round-trip of the small public template dictionary
        for given,q,size in zip(texts,ids.tolist(),n.tolist()):
            assert ''.join(recover[i] for i in q[:size])==given
        return ids,n
    return token,encode,recover
def templates(s):
    # Names never denote new independent training histories.
    a=[
        ([' Anna said, "','" Anna said that'.lstrip('"')],[' I',' she']),
        ([' Tom handed the keys to me. The keys now belong to',' I handed the keys to Tom. The keys now belong to'],[' me',' Tom']),
        ([' The word user takes the article',' The word hour takes the article'],[' a',' an']),
        ([' Copy exactly. It came form London. It came',' Copy exactly. It came from London. It came'],[' form',' from']),
        ([' The children were play',' The best tennis play'],['ing','er']),
        ([' The door is open. It is not',' The door is closed. It is not'],[' closed',' open'])]
    b=[
        ([' Sarah whispered, "',' Sarah whispered that'],[' I',' she']),
        ([' I borrowed the book from David. The book was lent by',' David borrowed the book from me. The book was lent by'],[' David',' me']),
        ([' Before the acronym URL we write',' Before the acronym MRI we write'],[' a',' an']),
        ([' Repeat the line. They came form Boston. They came',' Repeat the line. They came from Boston. They came'],[' form',' from']),
        ([' The team kept play',' The famous football play'],['ing','er']),
        ([' The glass is empty. It is not',' The glass is full. It is not'],[' full',' empty'])]
    return (a,b)[s]
def rows(templates,s,base,tools,split=False):
    tok,enc,vocab=tools
    prefixes,answers=templates
    ids,n=enc(prefixes)
    if split:
        assert (ids[ar(2),n-1]==tok(" play")).all()
        ids=t.cat([ids,t.zeros_like(ids[:,:1])],1)
        ids[ar(2),n-1]=tok(' pl');ids[ar(2),n]=tok('ay');n=n+1
    y=T([tok(v) for v in answers],I)
    hand=t.stack((y,y.flip(0)))
    a=ar(len(base)*2)%2
    return t.cat([base.repeat_interleave(2,0),ids[a]],1),hand[a],n[a]+base.size(1)
def query(w,x,y,length):
    vals=[]
    for b in ar(len(x)).split(256):
        z,_=passnet(w,x[b],grad=False)
        vals.append(z[ar(len(b)),length[b]-1])
    return scores(w,t.cat(vals),y)[0]
def grammar(s):
    nouns=('doctor farmer engineer dancer painter cook lawyer player' if not s else 'student driver artist soldier singer actor officer teacher').split()
    return [(' The '+n+' near the windows',' The '+n+'s near the window') if not s else
        (' Today the '+n+' beside the cars',' Today the '+n+'s beside the car') for n in nouns]
pairs=[[' is',' are'],[' was',' were'],[' does',' do'],[' seems',' seem']]
def subjects(s,base,tools):
    tok,enc,_=tools
    ids,n=enc([p for f in grammar(s) for p in f])
    answers=T([[tok(v) for v in pair] for pair in pairs],I)
    q=ar(len(base)*2)
    ix=q%len(ids)
    a=answers[:,None,:].expand(-1,len(q),-1).clone()
    a[:,1::2]=a[:,1::2].flip(2)
    return t.cat([base.repeat_interleave(2,0),ids[ix]],1),a,n[ix]+base.size(1)
def qa(w,x,y,length,U):
    # Grouped by actual last-token index. No padding visible on a scored path.
    out=t.empty((len(U)+1,4,len(x),4),device=D,dtype=F)
    for n in length.unique().tolist():
        for b in (length==n).nonzero().flatten().split(192):
            e=End(w,x[b,:n])
            z=[e.clean]
            for l,j in U:
                z.append(e.suffix(l,after(e,l)-write(e,l,j[None])))
            for p in range(4):out[:,p,b]=scores(w,t.stack(z),y[p,b])
    return out
def run(item):
    tools=setup()
    bank=prior('bank')['corpus'].long()&65535
    assert bank.shape==(4096,32)
    # Fixed document separator before a controlled suffix. Natural nuisance prefixes, no answer suffix.
    bank=bank[640:640+896,:9].clone();bank[:,8]=tools[0]('.')
    banks=[bank[128:512],bank[512:896]]
    names='quotation speaker pronunciation typo segmentation negation'.split()
    text=[];agreements=[];benefit=[]
    U=[(14,T(705,I)),(15,T(1501,I)),(7,T(439,I))]+[(7,j) for j in slots(7,3)]
    for l,j in U:valid(l,j[None])
    freq=(prior('bank')['corpus'].long()&65535).flatten().bincount(minlength=50304)
    # Dev masks: alternatives promoted by the intact donor among the fixed eight grammatical targets.
    w=physical(29052)
    x,y,n=subjects(0,bank[:128],tools)
    dev=qa(w,x,y,n,U)
    gain=(dev[:1,:,:,0]-dev[1:,:,:,0]).view(len(U),4,128,2).mean(2).flatten(1)
    chosen=gain.argmax(1)
    pop=freq[y[:,0]].flatten()
    mass=dev[0,:,:,0].exp().view(4,128,2).mean(1).flatten()
    for k in item['models']:
        w=physical(k)
        for s,base in enumerate(banks):
            for i,case in enumerate(templates(s)):
                x,y,n=rows(case,s,base,tools,split=(i==4 and s==1))
                q=query(w,x,y,n)
                ref=accuracy(q[:256]);a=accuracy(q[256:])
                text.append(dict(k=k,s=s,name=names[i],n=256,cal=ref,accuracy=a,ok=(t.minimum(ref,a)>=.75).all(),
                  counts=n[:2],frequency=freq[y[0]],mean=q[256:].view(-1,2,4).mean(0)))
            x,y,n=subjects(s,base,tools)
            sc=qa(w,x,y,n,U)
            v=sc[:,:,256:]
            diff=v[:1]-v[1:];diff[:,:,:,2]=v[1:,:,:,2]
            for p,pair in enumerate(pairs):
                cal=accuracy(sc[0,p,:256]);a=accuracy(v[0,p])
                ok=(t.minimum(cal,a)>=.75).all()
                val=diff[:,p].view(len(U),-1,2,4).mean(1)
                for j,(l,unit) in enumerate(U):
                    c=val[j];choice=c[:,0]-c[:,3]
                    agreements.append(dict(k=k,s=s,p=p,l=l,u=unit,n=256,cal=cal,acc=a,ok=ok,
                        response=c,conditional=choice,frequency=freq[y[p,0]],lengths=quant(n),
                        plus=(c[:,0]>.001)&(c[:,1]<-.02),minus=(c[:,0]<-.001)&(c[:,1]>.02)))
            if k==29052:
                b=diff[:,:,:,0].view(len(U),4,-1,2).mean(2).flatten(1)
                for j,(l,unit) in enumerate(U):
                    if l!=7:continue
                    q=chosen[j]
                    benefit.append(dict(s=s,u=unit,pick=q,dev=gain[j],gain=b[j],frequency=b[j,pop.argmax()],mass=b[j,mass.argmax()],
                         unchanged=b[j,gain[j].abs().argmin()],other=b[j,q^1],target=b[j,q],ok=b[j,q]>=.001))
        print('text',k,tick(),flush=True)
    return dict(tasks=text,agreement=agreements,beneficiary=benefit,frequency=pop,mass=mass,selection=chosen)
