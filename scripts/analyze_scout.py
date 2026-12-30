"""Recompute exploratory estimates entirely from exported NPZ/JSON files.

Usage: python scripts/analyze_scout.py outputs [destination]
Requires NumPy only; no models, GPU, network, credentials, or judge required.
Intervals resample held-out documents/prompt families, never individual tokens.
All unit/head selection uses discovery documents 0..63 or weights only.
"""
import json
from pathlib import Path
import sys
import numpy as np

SEED=61139


def interval(values):
    x=np.asarray(values,dtype=np.float64)
    x=x[np.isfinite(x)]
    if len(x)<2:return {'estimate':None,'ci95':None,'n_clusters':len(x)}
    rng=np.random.default_rng(SEED)
    boot=x[rng.integers(0,len(x),size=(2000,len(x)))].mean(1)
    return {'estimate':float(x.mean()),'ci95':np.quantile(boot,[.025,.975]).tolist(),
            'n_clusters':len(x),'ci_method':'percentile document/prompt-family bootstrap, 2000 draws; exploratory'}


def group_fit(labels, x, vocab):
    # vocab is fixed using discovery only. Unseen/rare tokens receive the global mean.
    means=np.repeat(x.mean(0,keepdims=True),len(vocab)+1,axis=0)
    mapping={int(t):i for i,t in enumerate(vocab)}
    ix=np.array([mapping.get(int(t),len(vocab)) for t in labels])
    for i in range(len(vocab)):
        if (ix==i).any():means[i]=x[ix==i].mean(0)
    return means,mapping


def predict(labels, means, mapping):
    return means[np.array([mapping.get(int(t),len(mapping)) for t in labels])]


def row(pid,values,metric,**extra):
    return {'phenomenon_id':pid,'metric':metric,**interval(values),'score_0_10':None,
            'status':'exploratory_unvalidated_adapter','selection_evidence':'not_confirmatory',**extra}


def mean_tokens(a):return np.asarray(a).mean(axis=-1)


def analyze(path, output):
    output.mkdir(exist_ok=True)
    units=json.loads((path/'units.json').read_text())
    complete=json.loads((path/'completion.json').read_text())
    arrays=[];tokens=[];attention=[];channel=[];scales=[]
    for d in range(128):
        with np.load(path/f'natural-{d:03d}.npz') as z:
            arrays.append(z['product'][0].transpose(1,0,2).reshape(256,-1))
            tokens.append(z['ids'][0]);attention.append(z['attention'][0]);channel.append(z['channel_max'][0]);scales.append(z['residual_median'][0])
    x=np.stack(arrays);del arrays
    ids=np.stack(tokens);attention=np.stack(attention);channel=np.stack(channel);scales=np.stack(scales)
    train=x[:64].reshape(-1,x.shape[-1]);test=x[64:]
    trainlabels=ids[:64].reshape(-1);testlabels=ids[64:].reshape(-1)
    label,count=np.unique(trainlabels,return_counts=True)
    vocab=label[np.argsort(-count)[:128]]
    vocab=np.array([t for t in vocab if (trainlabels==t).sum()>=20])
    means,mapping=group_fit(trainlabels,train,vocab)
    mu=train.mean(0);var=train.var(0)+1e-12
    fitted=predict(trainlabels,means,mapping)
    train_r2=1-((train-fitted)**2).mean(0)/var
    lexical=int(train_r2.argmax())
    # Independent held-out prediction, no re-selection on test data.
    pred=predict(testlabels,means[:,[lexical]],mapping).reshape(64,256)
    observed=test[:,:,lexical];null=((observed-mu[lexical])**2)
    ev=(null-(observed-pred)**2).mean(1)/var[lexical]
    rng=np.random.default_rng(SEED)
    shuffled=pred.reshape(-1)[rng.permutation(pred.size)].reshape(64,256)
    evnull=(null-(observed-shuffled)**2).mean(1)/var[lexical]
    rows=[row('M014',ev-evnull,'held-out current-token explained-variance excess over label permutation',
              selected_flat_unit=lexical,unadjusted_explained_variance=interval(ev))]
    # Lag model: current-token residuals then a previous-token component. Fit only on discovery.
    current_train=fitted.reshape(64,256,-1)[:,1:]
    residual=x[:64,1:]-current_train
    prevlabels=ids[:64,:-1].reshape(-1)
    pmeans,pmap=group_fit(prevlabels,residual.reshape(-1,residual.shape[-1]),vocab)
    pfit=predict(prevlabels,pmeans,pmap).reshape(residual.shape)
    gain=((residual**2-(residual-pfit)**2).mean((0,1))/var)
    lag=int(gain.argmax())
    current=predict(ids[64:,1:].reshape(-1),means[:,[lag]],mapping).reshape(64,255)
    prev=predict(ids[64:,:-1].reshape(-1),pmeans[:,[lag]],pmap).reshape(64,255)
    r=test[:,1:,lag]-current
    # Conditional permutation preserves the current-token stratum exactly.
    plabel=ids[64:,:-1].reshape(-1).copy();clabel=ids[64:,1:].reshape(-1)
    for t in np.unique(clabel):
        ix=np.where(clabel==t)[0];plabel[ix]=rng.permutation(plabel[ix])
    perm=predict(plabel,pmeans[:,[lag]],pmap).reshape(64,255)
    lag_delta=((r-perm)**2-(r-prev)**2).mean(1)/var[lag]
    rows.append(row('M015',lag_delta,'incremental lag-token predictive variance versus within-current-token permutation',selected_flat_unit=lag,
                    limitation='exploratory additive conditioning; no causal transfer claim'))
    # Position profile fixed on discovery, with content-rotation sensitivity.
    posmean=x[:64].mean(0);position_r2=1-((x[:64]-posmean)**2).mean((0,1))/var
    pos=int(position_r2.argmax());px=posmean[:,pos]
    y=test[:,:,pos]
    pev=(((y-mu[pos])**2-(y-px)**2).mean(1))/var[pos]
    offset=[]
    for d in range(64,128):
        with np.load(path/f'offset-{d:03d}.npz') as z:
            ox=z['product'][0].transpose(1,0,2).reshape(256,-1)[:,pos]
            offset.append((((ox-mu[pos])**2-(ox-px)**2).mean())/var[pos])
    rows.append(row('M016',pev,'held-out position-profile explained variance',selected_flat_unit=pos,
                    rotated_content_estimate=interval(offset),limitation='position index association; length/BOS intervention still required'))
    # Signed lexical poles: select one token on each tail using discovery, require distinct labels.
    tails=np.quantile(train,[.03,.97],axis=0)
    candidates=[]
    for unit in range(train.shape[1]):
        hi=trainlabels[train[:,unit]>=tails[1,unit]];lo=trainlabels[train[:,unit]<=tails[0,unit]]
        hp,hc=np.unique(hi,return_counts=True);lp,lc=np.unique(lo,return_counts=True)
        h=int(hp[hc.argmax()]);l=int(lp[lc.argmax()])
        score=(hc.max()/len(hi)+lc.max()/len(lo)) if h!=l else -1
        candidates.append((score,unit,h,l))
    _,pole,positive,negative=max(candidates)
    polevals=[]
    for d in range(64,128):
        hi=x[d,:,pole]>=tails[1,pole];lo=x[d,:,pole]<=tails[0,pole]
        # Empty tails remain missing, not zero; number of eligible documents is explicit.
        if hi.sum() and lo.sum():
            polevals.append(((ids[d,hi]==positive).mean()-(ids[d]==positive).mean())+
                            ((ids[d,lo]==negative).mean()-(ids[d]==negative).mean()))
        else:polevals.append(float('nan'))
    rows.append(row('M003',polevals,'sum of opposite-tail token enrichment over within-document token prevalence',
        selected_flat_unit=pole,positive_token=positive,negative_token=negative,
        limitation='lexical proxy only; semantic distinctness and computational roles unvalidated'))
    # Moment and clipping sensitivity; select on discovery, retain exact test inputs in NPZ.
    centered=train-mu
    k=(centered**4).mean(0)/var**2-3
    ku=int(k.argmax());held=test[:,:,ku]
    def kurt(a):
        v=a-a.mean(1,keepdims=True)
        return (v**4).mean(1)/(v.var(1)+1e-12)**2-3
    clipped=np.clip(held,*np.quantile(train[:,ku],[.001,.999]))
    rows.append(row('M051',kurt(held),'mean per-document excess kurtosis of discovery-selected neuron',
        selected_flat_unit=ku,clipped_001_999=interval(kurt(clipped)),lexical_tail_proxy=interval(polevals),
        limitation='short scout and sampled neurons; not a full-distribution or seed replication'))
    # All-head attention and residual channel summaries.
    sinkhead=np.unravel_index(attention[:64,:,:,0].mean(0).argmax(),attention.shape[1:3])
    uniform=np.mean(1/np.arange(17,257))
    sink=attention[64:,sinkhead[0],sinkhead[1],0]-uniform
    osink=[]
    for d in range(64,128):
        with np.load(path/f'offset-{d:03d}.npz') as z:osink.append(float(z['attention'][0,sinkhead[0],sinkhead[1],0]-uniform))
    rows.append(row('M021',sink,'first-token attention minus uniform causal-attention mass',selected_head=list(map(int,sinkhead)),
                    content_rotation=interval(osink),evidence_level='observational'))
    # Discovery fixes layer/channel; denominator is median absolute residual at that layer across positions.
    ratio=channel/(np.median(scales,axis=-1)[:,:,None]+1e-12)
    spike=np.unravel_index(np.median(ratio[:64],axis=0).argmax(),ratio.shape[1:])
    rows.append(row('M022',ratio[64:,spike[0],spike[1]],'channel maximum / typical residual magnitude',
        selected_layer_channel=list(map(int,spike)),evidence_level='observational',
        limitation='extremeness screen; five-property source phenotype and causal mechanism not adjudicated'))
    base=np.load(path/'baseline-metrics.npz')
    for label,pid in [('induction','M019'),('previous','M018')]:
        ca=np.load(path/f'head-{label}-candidate.npz');ra=np.load(path/f'head-{label}-random.npz')
        delta=(ca['ablated_nll'][:,32:63]-ca['nll'][:,32:63]).mean(1)-(ra['ablated_nll'][:,32:63]-ra['nll'][:,32:63]).mean(1)
        copying=(ca['shuffled_nll'][:,32:63]-ca['nll'][:,32:63]).mean(1)
        rows.append(row(pid,delta,'copy-position NLL ablation increase minus same-layer comparator increase',
            copying_behavior_advantage=interval(copying),selected_head=units[label+'_head'] if label=='induction' else units['previous_token_head'],
            limitation='source-level mediation and natural-prompt generalization still required'))
    qdata=[]
    for q in range(4):
        a=np.load(path/f'quadrant-{q}-matched-0.npz');b=np.load(path/f'quadrant-{q}-matched-1.npz')
        effect=mean_tokens(a['nll']-b['nll']);qdata.append(effect)
    rows.append(row('M011',qdata[3]-qdata[0],'double-negative versus double-positive quadrant damage, each minus matched ablation',
        limitation='local late-layer NLL extension; not original long-reasoning phenotype; inspect exported count/magnitude matching'))
    random=np.load(path/'intervention-random-2.npz')
    if (path/'intervention-entropy-2.npz').exists():
        a=np.load(path/'intervention-entropy-2.npz')
        rows.append(row('M049',mean_tokens(a['entropy']-random['entropy']),
            'entropy change from doubling entropy candidate minus random late neuron',
            target_rank_change=interval(mean_tokens(a['target_rank']-base['target_rank'][64:])),
            loss_change=interval(mean_tokens(a['nll']-base['nll'][64:])),
            final_rms_change=interval(mean_tokens(a['final_rms']-base['final_rms'][64:])),
            limitation='norm mediation, token-rank preservation and source-positive control remain gates'))
    else:rows.append({'phenomenon_id':'M049','status':'not_applicable_no_final_norm','score_0_10':None})
    a=np.load(path/'intervention-token-2.npz')
    delta=(a['class_positive']-a['class_negative'])-(random['class_positive']-random['class_negative'])
    rows.append(row('M050',mean_tokens(delta),'fixed positive-minus-negative token-set probability shift versus random-neuron dose',
        limitation='weight-derived sets; semantic token-class labeling and off-target controls remain unvalidated'))
    rows.sort(key=lambda r:r['phenomenon_id'])
    result={'model':complete['model'],'rows':rows,'stage':'scout','scores_calibrated':False,
        'baseline_nll':interval(mean_tokens(base['nll'])),'selection_rule':'none; feasibility study only'}
    (output/'estimates.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    # Exact per-cluster numerators behind summary cells for independent analysis.
    np.savez_compressed(output/'estimate-clusters.npz',M003=np.array(polevals),M011=qdata[3]-qdata[0],M014=ev-evnull,
        M015=lag_delta,M016=pev,
        M021=sink,M022=ratio[64:,spike[0],spike[1]],M051=kurt(held))
    return result


def main():
    root=Path(sys.argv[1]);results=[]
    dest=Path(sys.argv[2]) if len(sys.argv)>2 else root
    for path in sorted(root.iterdir()):
        if path.is_dir() and (path/'completion.json').exists():results.append(analyze(path,dest/path.name))
    output={'status':'exploratory_scout','results':results,'failures':json.loads((root/'failures.json').read_text()),
        'decision_score_policy':'Exploratory estimates have no calibrated 0–10 scores.'}
    (dest/'summary.json').write_text(json.dumps(output,indent=2,allow_nan=False)+'\n')
    if output['failures'] or len(results)!=3:
        raise RuntimeError('Incomplete scout. Check failures.json and completion files.')
    lines=['# Between Checkpoints model scout','',output['decision_score_policy'],'',
           '| Model | Effect | Raw estimate | Cluster 95% CI | n | Status |',
           '|---|---|---:|---|---:|---|']
    for result in results:
        for r in result['rows']:
            estimate=r.get('estimate');ci=r.get('ci95')
            lines.append(f"| {result['model']['id']} | {r['phenomenon_id']} | {estimate if estimate is not None else '—'} | {ci if ci else '—'} | {r.get('n_clusters','—')} | {r['status']} |")
    (dest/'summary.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({'analysis_complete':len(results),'failed_models':len(output['failures'])}),flush=True)


if __name__=='__main__':main()
