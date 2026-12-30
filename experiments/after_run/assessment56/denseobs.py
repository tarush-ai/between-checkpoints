from lib import *
class Probe:
    def __init__(self):
        lexical=arr('lexical').long()
        ix=lexical[:,31:-1]
        g=t.Generator(device=gpu).manual_seed(87202)
        chosen=[];used=t.zeros(len(ix),device=gpu,dtype=t.bool)
        for token in [285,253]:
            yes=ix==token
            rows=(yes.any(1)&~used).nonzero().flatten()
            rr=rows[t.randperm(len(rows),device=gpu,generator=g)[:256]]
            assert len(rr)==256
            used[rr]=True
            pos=yes[rr].long().argmax(1)+31
            chosen.append(lexical[rr[:,None],pos[:,None]+A(33)-31])
        data=t.stack(chosen,1).flatten(0,1)
        self.lex=data[:,:32].clone()
        self.answer=data[:,32].clone()
        self.orient=t.where(self.lex[:,-1]==253,1.,-1.)
        assert (self.orient.view(2,-1).sum(1)==0).all()
        self.panels={}
        x=self.lex.clone();y=x.clone()
        x[:,-1]=253;y[:,-1]=285
        self.panels[0]=(t.cat([x,y]),self.answer,None)
        ja,jb,jt,jf=[t.cat(q) for q in zip(lists(9021,256),lists(9022,256))]
        self.panels[4]=(t.cat([ja,jb]),jt,jf)
        self.cases={r['parent']:r for r in src('selection')['cases']}
        self.units={}
    def eval(self,w,key,family,lock):
        row=self.cases[key]
        i,u=divmod(row['unit'],1536)
        assert mask[i,u]
        ids,tgt,foil=self.panels[family]
        x=layers(w,w['wte.weight'][ids],0,i)
        clean,n,h,*_=oracle.block(w,i,x,record=True)
        p=n[:,-1]
        V=W(w,i,'ff_out').T
        if lock:
            # Parent-only magnitude and writer norm match. No outcome used for controls.
            f=t.stack([p.abs().mean(0),V.norm(dim=1)],1).clamp_min(1e-15).log()
            dist=((f-f[u])**2).sum(1)
            dist=dist.masked_fill(~mask[i]|(A(1536)==u),t.inf)
            match=dist.argmin()
            alt=(mask[i]&(A(1536)!=u)&(A(1536)!=match)).nonzero().flatten()
            g=t.Generator(device=gpu).manual_seed(7821+key)
            self.units[key]=t.stack([I(u),match,alt[t.randperm(len(alt),generator=g,device=gpu)[0]]])
        units=self.units[key]
        m=len(p)//2
        def metric(b):
            if family==0:
                lp=logprob(w,b,tgt.repeat(2))
                return (lp[:m]-lp[m:])*self.orient
            d=w['ff_out.weight'][tgt]-w['ff_out.weight'][foil]
            score=(oracle.rms(b)*w['ln_f.weight']*d.repeat(2,1)).sum(-1)
            return score[:m]-score[m:]
        base=metric(layers(w,clean,i+1)[:,-1])
        # Clean, component deletion, two controls, identity rewrite and restoration after deletion.
        vecs=[]
        for arm in range(5):
            val=p.clone()
            if arm<3:val[:,units[arm]]=0
            if arm==3:val[:,u]=p[:,u]
            if arm==4:
                z=val[:,u].clone()
                val[:,u]=0
                val[:,u]+=z
            y=clean.clone()
            y[:,-1]=h[:,-1]+F.linear(val,W(w,i,'ff_out'))
            vecs.append(base-metric(layers(w,y,i+1)[:,-1]))
        delta,ctrl,rand,sham,restore=vecs
        act=(p[:m,u]-p[m:,u])*row['polarity']
        values=t.stack([base,act,delta,ctrl,rand,delta-ctrl,delta-rand,sham,restore],1).view(2,256,9)
        assert values[:,:,-2:].abs().max()<.0008
        return values
    def calibration(self,k,w):
        fam=self.cases[k]['family']
        a=self.eval(w,k,fam,True);b=self.eval(w,k,4-fam,False)
        b0=ci(a.transpose(0,1),4)
        return dict(clean=b0,control=ci(b.transpose(0,1),4),go=(b0[:,0,1]>0).all(),errors=a[:,:,-2:].abs().max(),units=self.units[k])
if __name__=='__main__':
    p=Probe()
    run(p.calibration)
