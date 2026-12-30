"""Independent accounting from signed cell counts, separate from table rendering."""
from project27 import *
def run(item):
    main=receipt('main');reg=receipt('reg');cond=receipt('cond')
    rows=[receipt('w'+str(k))['science'] for k in item['windows']]
    assert all(r['k']==k for r,k in zip(rows,item['windows']))
    answers={}
    for key in ['raw','radial']:
        m=main['score']['cells'][key]
        y=[v['scores'][key] for v in rows]
        c=T([x['confusion']['end'] for x in y],I).reshape(-1,3,3)
        n=c.sum()
        rev=c[:,0,2].sum()+c[:,2,0].sum()
        tp=T([x['reversals']['mean'] for x in y],I).reshape(-1,9).sum(0)
        assert n==m['total'][0] and rev==m['total'][3] and tp[1]==m['total'][6]
        per=T([r['n'] for r in y],I).reshape(3,4,3,2,-1)
        changes=per[...,5].sum((1,2,3))
        assert (changes>0).sum()>=2
        for r in y:
            for q in r['examples']:
                a=T(q['values']);vel=T(q['projected_velocity'])
                term=-((a[1:]+a[:-1])*(vel-vel.mean())).sum()
                assert abs(term-q['cov'])<=q['radius']
                assert q['ordered']*q['mean']<0 and min(abs(q['ordered']),abs(q['mean']))>q['guard']+q['radius']
            for q in r['order']['examples']:
                z=T(q['projection']);x=T(q['values']);ix=T(q['indices'],I)
                assert (ix.sort(1).values==ar(21)).all()
                val=((x[ix][:,1:]+x[ix][:,:-1])*z.diff()).sum(1)
                scores=T(q['score'])
                assert ((val+scores)-(val+scores)[2]).abs().max()<q['radius']
        enc={}
        for code in ['byte46','S6']:
            data=T([v['code'][code]['old']['n'] for v in y],I)
            assert data[...,2].sum()==0 and data[...,8].sum()==0
            missing=data[...,5].sum((1,2))
            audit=receipt('recover'+key)['science']
            assert missing.sum()==1 and missing[item['windows'].index(audit['k'])]==1
            assert audit['mode']==key and audit['results'][code]['certified']
            assert audit['results'][code]['bound']<abs(audit['results'][code]['margin'])
            enc[code]=dict(missing=missing,repair=audit['results'][code])
        answers[key]=dict(total=n,hits=tp[1],calls=tp[0],truth=rev,precision=tp[1].double()/tp[0],
            recall=tp[1].double()/rev,changes=changes,age_reversals=per[...,3].sum((1,2,3)),
            incidence=rev.double()/n,per_million=changes.sum().double()*1e6/n,code=enc)
    panels=[b for k in ('r0','r1','r2') for b in receipt(k)['science']['panels']]
    basic=T([[x['n']['0_20_0_0'][j] for j in range(5)] for x in panels],I).sum(0)
    assert t.equal(basic,T(cond['arms']['0_20_0_0'],I))
    assert t.equal(basic[0,5:9],T(cond['all'][:4],I))
    panels0=T([[x['corners']['cells']['0_20_0_0']['strata'][j]['n'] for j in range(5)] for x in rows],I).sum(0)
    assert t.equal(panels0,T(main['behavior']['table']['0_20_0_0']['n'],I))
    def compare(x):
        rates=x[:,3].double()/x[:,1]
        return dict(rates=rates,support=x[:,1],resolved=x[:,3],ratio=rates[1]/rates[0],
             ordered=x[0,6].double()/x[0,5],displacement=x[0,7].double()/x[0,5])
    # Matched agreements sampled with replacement. These are draw frequencies.
    versions={}
    for name,m in [('original',reg),('fresh',main)]:
        z=m['score']['cells']['raw']
        versions[name]=dict(odds=z['dense_rates'][9],perms=z['perms'],truth=z['total'],
            behavior=m['behavior']['trial']['n'],sparse=z['sparse_pass'],reader=m['behavior']['reader']['reject'])
    return dict(alloc=answers,fresh=compare(panels0),reserve=compare(basic),versions=versions)
