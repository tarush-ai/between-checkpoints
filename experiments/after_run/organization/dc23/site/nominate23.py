from select23 import load
from metrics18 import T
def run(item,grant):
    docs=load(grant)
    arms=item['choices']+['mixed','heuristic','random']
    def unpack(group):
        assert len(group)==len(arms) and all(a['component_test']['exact_all']==8 for a in group)
        for field in ['parent','endpoint','proof','records','bank']:
            assert all(a[field]==group[0][field] for a in group)
        return {a['item']['observer']:a['wall_s'] for a in group}
    rows=[unpack(q['group']) for q in docs.values()]
    assert len(rows)==3
    costs=T([[r[n] for n in arms] for r in rows])
    pooled=costs.sum(0)
    gain=pooled[:7].min()/pooled[7]-1
    return dict(winner='mixed' if gain>=.03 else item['fixed'],gain=float(gain),
         best_fixed=arms[int(pooled[:7].argmin())],columns=arms,elapsed=costs.tolist(),selection=item['selection'])
