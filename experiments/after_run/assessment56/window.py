from denseobs import *
class Observer(Probe):
    def prepare(self,tr,key):
        self.key=key
        self.r=self.cases[key]
        self.fam=self.r['family']
        self.bounds=[self.r['event'],self.r['quiet']]
        self.values={}
        self.units[key]=I(src('calibration')['states'][str(key)]['units'])
        assert src('calibration')['states'][str(key)]['go']
        self.call(tr,key)
    @t.no_grad()
    def call(self,tr,k):
        if not any(start<=k<=start+20 for start in self.bounds):return
        w={n.removeprefix('model.').removeprefix('transformer.'):p.detach() for n,p in tr.model.named_parameters()}
        self.values[k]=t.stack([self.eval(w,self.key,family,False) for family in [self.fam,4-self.fam]])
    def complete(self,start,end):
        assert len(self.values)==42
        def trace(s):
            return t.stack([self.values[k] for k in range(s,s+21)])
        evt,ctrl=map(trace,self.bounds)
        def describe(x):
            z=ci(x.movedim(3,0),4)
            y=ci((x-x[:1]).movedim(3,0),4)
            gap=x-(x[:1]+(x[-1:]-x[:1])*(A(21)/20).view(21,1,1,1,1))
            err=ci(gap.movedim(3,0),4)
            return dict(level=z,from_start=y,interpolation_error=err,sham=x[...,7:].abs().max())
        def combined(x):
            levels=ci(x.movedim(3,0),4)
            stats=[]
            for stride in [1,2,5,10,20]:
                for offset in range(stride):
                    keep=((A(21)-offset)%stride==0)|(A(21)==0)|(A(21)==20)
                    sub=x[keep]
                    z=ci((sub-sub[:1]).movedim(3,0),4)
                    harm=z[:,0,:,5:7,:]
                    pos=(harm[...,1]>.02).all((1,2));neg=(harm[...,2]<-.02).all((1,2))
                    response=levels[keep,0,:,1,1]
                    stats.append([stride,offset,len(sub),pos.sum(),neg.sum(),(response>0).all(1).sum()])
            return stats
        dates=A(21)+self.r['event']
        in_run=(dates>=self.r['begin'])&(dates<=self.r['last'])
        assert in_run.any() and (~in_run).any()
        diff=lambda x:x[in_run].mean(0)-x[~in_run].mean(0)
        event=diff(evt);quiet=diff(ctrl)
        above=ci((event-quiet).movedim(2,0),4)
        assert max(evt[...,7:].abs().max(),ctrl[...,7:].abs().max())<.002
        return packout(dict(event=describe(evt),quiet=describe(ctrl),effect=ci(event.movedim(2,0),4),control=ci(quiet.movedim(2,0),4),diff=above,
            strides=[combined(evt),combined(ctrl)],in_run=in_run,case=self.r))
