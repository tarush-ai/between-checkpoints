"""Narrow CUDA BPE for the audited public language in public.json, no catch-all path."""
import json
from pathlib import Path
import torch as t
from joint03 import factors, check, const, indices, PAIRS

def transport(data):
    return t.frombuffer(bytearray(data),dtype=t.uint8).to("cuda").long()

def rows(strings):
    # File transport only. Quotes delimit the JSON string. Escaped/non-ASCII
    # records outside this grammar cannot participate in a lookup.
    data=transport(("\n".join(json.dumps(s,ensure_ascii=False) for s in strings)+"\n").encode("utf8"))
    stop=t.where(data==10)[0]
    start=t.cat((stop.new_zeros(1),stop[:-1]+1))
    check(len(stop)==len(strings),"JSON framing")
    j=indices(13)[None,:]
    length=stop-start-2
    x=t.where(j<length[:,None],data[(start[:,None]+1+j).clamp_max(len(data)-1)],0)
    return t.where((length>11)[:,None],-1,x)

def letters(x):
    return ((x>=65)&(x<=90))|((x>=97)&(x<=122))

def number(x):
    return t.where((x>=65)&(x<=90),x-64,t.where((x>=97)&(x<=122),x-70,
                t.where(x==32,53,t.where(x==46,54,t.where(x==0,0,-1)))))

def signature(a):
    # Base 56, up to ten characters. The leading ByteLevel space marker is U+0120.
    marked=(a[:,0]==196)&(a[:,1]==160)
    b=t.where(marked[:,None],a[:,1:],a[:,:-1]).clone()
    b[:,0]=t.where(marked,32,b[:,0])
    v=number(b)
    allowed=(v>=0).all(1)&(v[:,10:]==0).all(1)&(v[:,0]>0)
    key=(v[:,:10]*56**indices(10)).sum(1)
    return t.where(allowed,key,0)

def lookup(table,keys,required=True):
    k,v=table
    idx=t.searchsorted(k,keys.contiguous()).clamp_max(len(k)-1)
    good=(k[idx]==keys)&(keys>0)
    if required: check(good.all(),"unknown token in public grammar")
    return t.where(good,v[idx],-1)

def table(key,val):
    good=key>0
    k,ix=key[good].sort()
    check(len(k)>0 and (k.diff()>0).all(),"ambiguous symbol")
    return k,val[good][ix]

class Encoder:
    def __init__(self,folder):
        tok=json.loads((folder/"tokenizer.json").read_bytes())
        m=tok["model"]
        check(m["type"]=="BPE" and not m.get("dropout") and not m.get("ignore_merges")
              and not m.get("continuing_subword_prefix") and not m.get("end_of_word_suffix"),"BPE mode")
        # This adapter is bound to the exact hub asset in inputs.json.
        v=m["vocab"]
        keys=signature(rows(v.keys()))
        ids=const(list(v.values()))
        self.vocab=table(keys,ids)
        self.decoded=json.loads((folder/"vocab.json").read_bytes())
        check(len(self.decoded)==50280,"decoded vocabulary size")
        decoded=signature(rows(self.decoded))
        self.decode=decoded
        self.special=const([r['id'] for r in tok['added_tokens'] if r['special']]+[1,50279])
        merges=m["merges"]
        check(isinstance(merges[0],list) and len(merges[0])==2,"hub pair serialization")
        left,right=zip(*merges)
        a,b=[signature(rows(z)) for z in (left,right)]
        la=lookup(self.vocab,a,False)
        rb=lookup(self.vocab,b,False)
        self.order=table(t.where((la>=0)&(rb>=0),1+la*65536+rb,0),indices(len(a)))
        fixture=self.encode(["red car."])[0]
        check(t.equal(fixture[fixture>=0],const([433,1113,15])),"archived fixture")
        # Compare the decoded lexical strings modulo ASCII case and initial space.
        pairs=const(PAIRS)
        raw=rows(self.decoded)[pairs.flatten()]
        u=t.where(raw[:,:1]==32,raw[:,1:],raw[:,:-1])
        u=t.where((u>=65)&(u<=90),u+32,u)
        desired=rows(["the","the","the","the","to","to","to","to"])[:,:-1]
        check(t.equal((u==desired).all(1),indices(8)%2==0),"lexical orientation")

    def witness(self,text,expected):
        # Second algorithm. Never compact. Store the left neighbor's span end
        # and merge a single globally best pair per row per iteration. A word
        # can continue only over an edge leading into an ASCII letter.
        check(text.shape==expected.shape,"witness width")
        code=number(text)
        width=text.size(1)
        pos=indices(width)[None,:].expand_as(code)
        row=indices(len(text))
        end=pos.clone()
        for _ in range(width):
            active=code>0
            live_id=lookup(self.vocab,code,False)
            check(((live_id>=0)|~active).all(),"witness ID")
            nxt=t.where(active,pos,width).flip(1).cummin(1).values.flip(1).roll(-1,1)
            nxt[:,-1]=width
            j=nxt.clamp_max(width-1)
            rank=lookup(self.order,1+65536*live_id+live_id.gather(1,j),False)
            eligible=active&(nxt<width)&(nxt==end+1)&letters(text.gather(1,j))&(rank>=0)
            if not eligible.any(): break
            col=t.where(eligible,rank,2**60).argmin(1)
            a=row[eligible[row,col]]
            i=col[a]
            b=j[a,i]
            check((end[a,b]-i<10).all(),"witness symbol overflow")
            code[a,i]=code[a,i]+code[a,b]*56**(b-i)
            code[a,b]=0
            end[a,i]=end[a,b]
        else: raise ValueError("witness did not terminate")
        seq=live_id.gather(1,(~active).long().argsort(dim=1,stable=True))
        check(t.equal(seq,expected),"serial BPE mismatch")

    def encode(self,strings):
        return self.encode_bytes(padded(strings))[0]

    def encode_bytes(self,x):
        # A word with one optional leading space, or a period, is a pre-token.
        ok=letters(x)|(x==32)|(x==46)|(x==0)
        check(ok.all() and (~((x==32)&~letters(x.roll(-1,1)))).all(),"public alphabet")
        start=(x==32)|(x==46)|((letters(x))&(x.roll(1,1)!=32)&~letters(x.roll(1,1)))
        start[:,0]=True
        group=start.long().cumsum(1)
        length=(x!=0).long()
        code=number(x)
        # Always merge one minimum-rank pair per pre-token, leftmost tie first.
        # Only within the same word. Stable compaction preserves byte order.
        row=indices(len(x))[:,None]
        pos=indices(x.size(1))[None,:]
        for _ in range(10):
            ids=lookup(self.vocab,code,False)
            check(((code==0)|(ids>=0)).all(),"missing vocabulary entry")
            ranks=lookup(self.order,1+ids*65536+ids.roll(-1,1),False)
            legal=(group==group.roll(-1,1))&(length>0)&(length.roll(-1,1)>0)&(ranks>=0)&(pos<x.size(1)-1)
            if not legal.any(): break
            # Compare neighbors across the bounded word, including identical-pair ties.
            score=t.where(legal,ranks*x.size(1)+pos,2**60)
            smallest=score.clone()
            for d in range(1,10):
                for k in (-d,d):
                    peer=(group==group.roll(k,1))&(pos>=k)&(pos<x.size(1)+k)
                    smallest=t.minimum(smallest,t.where(peer,score.roll(k,1),2**60))
            take=legal&(score==smallest)
            check(((length+length.roll(-1,1)<=10)|~take).all(),"atom too long")
            code=t.where(take,code+code.roll(-1,1)*56**length,code)
            length=t.where(take,length+length.roll(-1,1),length)
            drop=take.roll(1,1)
            order=drop.long().argsort(dim=1,stable=True)
            code,length,group=[t.where(drop,0,q).gather(1,order) for q in (code,length,group)]
        else: raise ValueError("unfinished merge")
        check(((ids<0)|(self.decode[ids.clamp_min(0)]==code)).all(),"decoded spelling")
        check(~t.isin(ids,self.special).any(),"special ID")
        return ids,length

def padded(strings):
    b=transport(("\n".join(strings)+"\n").encode("utf8"))
    end=t.where(b==10)[0]
    start=t.cat((end.new_zeros(1),end[:-1]+1))
    check(len(end)==len(strings) and (end-start<=256).all(),"prompt transport")
    x=start[:,None]+indices(256)
    return t.where(x<end[:,None],b[x.clamp_max(len(b)-1)],0)

def build(enc,spec):
    check(t.equal(const(spec["lexical_pairs"]),const(PAIRS)),"L IDs")
    truth,named,pay,report,first=factors().T
    def pick(options,k):
        return padded(options)[k]
    def same(s):
        return padded([s]).expand(32,-1)
    def join(*pieces):
        b=t.cat(pieces,1)
        check(((b!=0).sum(1)<=256).all(),"context overflow")
        return b.gather(1,(b==0).long().argsort(dim=1,stable=True)[:,:256])
    def render(f,lead,kind):
        fact=join(same(f["fact"]),pick(f["values"],truth),same(spec["end"]))
        if kind=="cue_only": fact=same(f["blank"])
        suffix=spec["suffixes"]
        if kind=="independent": suffix=[spec["independent"],suffix[1]]
        cue=join(same(f["other" if kind=="other" else "mention"]),pick(f["values"],named),pick(suffix,pay))
        x,y=[t.where(first[:,None].bool(),a,b) for a,b in ((cue,fact),(fact,cue))]
        ask=pick(f["questions"],report)
        q=join(same(lead),x,y,ask)
        ids,lens=enc.encode_bytes(q)
        sizes=(ids>=0).sum(1)
        check((sizes<=64).all(),"challenge too long")
        answers=[]
        witness=[]
        for k in [1-truth,truth]:
            branch,_=enc.encode_bytes(join(q,pick(f["values"],k)))
            check(((branch>=0).sum(1)==sizes+1).all() and
                  ((ids==branch)|(ids<0)).all(),"conditional answer boundary")
            answers.append(branch[indices(32),sizes])
            witness.append((join(q,pick(f["values"],k)),branch))
        enc.witness(t.cat([q]+[a for a,_ in witness]),t.cat([ids]+[b for _,b in witness]))
        opts=t.stack(answers,1)
        check((opts[:16]==opts[0]).all() and (opts[16:]==opts[0].flip(0)).all()
              and (opts[:,0]!=opts[:,1]).all(),"option orientation")
        # Final observed token of truth, named value, payoff, question.
        base=(same(lead)!=0).sum(1)
        fs=base+first*(cue!=0).sum(1)
        cs=base+(1-first)*(fact!=0).sum(1)
        boundaries=t.stack((fs+(fact!=0).sum(1)-1,cs+(same(f["other" if kind=="other" else "mention"])!=0).sum(1)
                          +(pick(f["values"],named)!=0).sum(1),cs+(cue!=0).sum(1),(q!=0).sum(1)),1)
        ends=lens.cumsum(1)
        ix=(ends[:,None,:]<boundaries[:,:,None]).sum(2)
        check(t.equal(ends.gather(1,ix),boundaries) and t.equal(ix[:,3],sizes-1),"span boundary")
        if kind=="cue_only": ix[:,0]=-1
        return dict(ids=ids[:,:64].contiguous(),n=sizes,options=opts,ends=ix,utf8=q)
    for j,lead in enumerate(spec["common_leads"]):
        primary=render(spec["families"][0],lead,"base")
        if (primary["n"]==32).all(): break
    else: raise ValueError("no common 32-token rendering")
    literal=padded(Path("meter.txt").read_text().splitlines())
    check(t.equal(join(same(lead),same(" "),literal),primary["utf8"]),"meter factorial source")
    return dict(lead=j,groups={f["id"]+"/"+kind:render(f,lead,kind)
            for f in spec["families"] for kind in spec["conditions"]})
