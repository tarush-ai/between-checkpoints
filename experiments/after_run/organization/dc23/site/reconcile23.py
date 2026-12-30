import score23,audit23,hashlib,json,torch as t
def run(item,grant):
    a=score23.run(item,grant);b=audit23.run(item,grant)
    assert len(a['cards'])==15 and a['cards']==b['graded'],(a['cards'],b['graded'])
    assert a['facts']['original']==b['original'] and a['facts']['totals']['training']==b['updates']
    assert len(a['blocks'])==len(b['blocks'])
    for left,right in zip(a['blocks'],b['blocks']):
        assert left['source']==right[0] and left['ordinal']==int(right[1])
    primary=t.tensor([[r[k] for k in ('tps','useful_mfu','trainer_s')] for r in a['blocks']],device='cuda',dtype=t.float64)
    second=t.tensor([v[2:] for v in b['blocks']],device='cuda',dtype=t.float64)
    assert t.allclose(primary,second,atol=1.e-12,rtol=1.e-11),(primary-second).abs().amax(0).tolist()
    for arm in ['D','combined']:
        D=lambda x:t.as_tensor(x,dtype=t.float64,device='cuda')
        assert t.allclose(D(b['ratios'][arm]),D(a['facts']['ratio_'+arm]),rtol=1.e-12,atol=1.e-14)
        assert t.allclose(D(b['total_rate'][arm]),D([r['tps'] for r in a['facts']['service'][arm]]),rtol=1.e-12,atol=1.e-14)
    for u,v in zip(a['facts']['integrated'],b['integrated']):
        assert u['parity']==v['parity'] and u['gain']==v['gain']
    seal=lambda x:hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
    return dict(verified=True,cards=a['cards'],blocks=len(primary),source_digests=[seal(a),seal(b)],max_abs=(primary-second).abs().amax(0).tolist())
