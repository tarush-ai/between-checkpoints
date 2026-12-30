"""Check history alignment on a common eligible subset. No protected address comparisons."""
from natural14 import *
from pool14 import call
def run(s):
    bank=t.load(io.BytesIO(h.raw("initial")),map_location=D,weights_only=True)
    init={k.removeprefix("transformer."):v for k,v in bank.items()}
    for n in ("wte.weight","ff_out.weight"):init[n]=init[n][:50280]
    markers=visible()
    rows={}
    for k,z in [(0,100000),(21240,121250),(29052,129052)]:
        a,b=init if k==0 else load(k),load(z)
        assert set(a)==set(b)
        same=[];names=[]
        for name in a:
            def selected(w):
                u=w[name]
                if name.startswith("blocks."):
                    l=int(name.split(".")[1])
                    if name.endswith(".ff_out.weight"):return u[:,markers[l]]
                    if name.endswith(".ff_proj.weight"):return u[markers[l].repeat(2)]
                return u
            va,vb=selected(a),selected(b)
            same.append(t.stack([(va.view(t.int32)==vb.view(t.int32)).sum(),T(va.numel()),(va-vb).abs().max()]))
            names.append(name)
        totals=t.stack(same)
        emit("ORIGIN",[k,names,totals])
        panel={}
        for l in (1,2):
            idx=roster(a,k,l)
            A,B=[unit(params(q,l)[0].T[idx].double()) for q in (a,b)]
            dot=(A*B).sum(1)
            metrics=[]
            for u in range(2):
                a1,b1=[pca(q[1-u::2],1)[1][0] for q in (A,B)]
                x,y=[(q[u::2]@axis).square() for q,axis in ((A,a1),(B,b1))]
                shared=t.isin(x.topk(73).indices,y.topk(73).indices).sum()
                null=t.stack([t.isin(x.topk(73).indices,at(len(y),16041+i)[:73]).sum() for i in range(128)])
                metrics.append(t.stack([(a1@b1).square(),rho(x,y),shared,null.double().mean(),null.max()]))
            panel[l]=[quant(dot),t.stack(metrics)]
        rows[k]=dict(matching=totals[:,:2].sum(0),tensors=(totals[:,0]==totals[:,1]).sum(),dif=totals[:,2].max(),panel=panel)
        tick()
    visits=T([[0.,0.],[21240.,21250.],[29052.,29052.]])
    return dict(alignment=rows,slots=visits*96*2048,progress=visits/29052),{}

