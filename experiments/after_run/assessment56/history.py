from lib import *
def merged(*names):
    rows={}
    for name in names:
        if Path("in_"+name).exists():
            for k,v in src(name)['states'].items():
                assert k not in rows
                rows[k]=v
    return rows
class History:
    def __init__(self,rows):
        self.rows=rows
        self.order=I(list(map(int,rows))).argsort()
        self.k=I(list(map(int,rows)))[self.order]
        self.ok=T(M['calendar']).bool()
        assert self.ok[self.k].all()
    def V(self,*path):
        def one(x):
            for key in path:x=x[key]
            return x
        return t.as_tensor([one(x) for x in self.rows.values()],device=gpu,dtype=t.float64)[self.order]
    def test(self,y):
        d=self.k
        assert y.shape==d.shape
        def track(z,k):
            yes=k[z];fail=k[~z]
            pairs=k[:-1][z[:-1]&z[1:]]
            after=fail[fail>yes[0]] if len(yes) else k[:0]
            return dict(n=len(k),pass_n=len(yes),first=yes[:1],repeat=pairs[:1],last=yes[-1:],loss=after[:1],latest_fail=fail[-1:],end=z[-1],init=z[0] if k[0]==0 else None,starts=k[1:][z[1:]&~z[:-1]],drops=k[1:][~z[1:]&z[:-1]])
        r=track(y,d)
        r['dates']=d[y]
        if Path('in_grid').exists():
            for n in ('8','16','32','64'):
                sub=t.isin(d,I(src('grid')[n]))
                if sub.sum()==int(n):r[n]=track(y[sub],d[sub])
        return r
def first_checks(h):
    v=h.V
    b=v('behavior')[:,1]>0
    tests={'behavior':b,'both_context':(v('long_vs0')[:,:,1]>0).all(1),'original':v('orig_vs0')[:,1]>0}
    for j in ('B9H0','B6H11','B8H5'):
        tests[j]=b&(v(j)[:,:,1]>0).all(1)
        tests[j+'damage']=b&(v(j)[:,2,1]>0)
    return tests
if __name__=='__main__':
    r=merged('initial','extra','refine')
    h=History(r)
    save(**{'history.json':packout({k:h.test(x) for k,x in first_checks(h).items()})})
