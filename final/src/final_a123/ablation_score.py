"""Paired source-group bootstrap; all contrasts final minus control."""
import numpy as np
from rapidfuzz.distance.Levenshtein import distance

def evaluate(rows,labels,draws=10000):
    assert rows and len(rows)==len(labels)==len({r['key'] for r in rows})
    methods=list(rows[0]['results'])
    assert all(set(r['results'])==set(methods) for r in rows)
    gt=[labels[r['key']] for r in rows];lens=np.array([len(g) for g in gt]);assert np.all(lens>0)
    err={m:np.array([distance(r['results'][m]['text'],g) for r,g in zip(rows,gt)]) for m in methods}
    times={m:np.array([r['results'][m]['ms'] for r in rows]) for m in methods if 'ms' in rows[0]['results'][m]}
    assert all(np.all(np.isfinite(v)&(v>0)) for v in times.values())
    def metrics(ix,m):
        e=err[m][ix];v=dict(n=len(ix),correct=int((e==0).sum()),accuracy_pct=float(100*(e==0).mean()),cer_pct=float(100*e.sum()/lens[ix].sum()),errors=int(e.sum()),characters=int(lens[ix].sum()))
        if 'candidates' in rows[0]['results'][m]:
            cs=[rows[i]['results'][m]['candidates'] for i in ix]
            v.update(oracle_pct=100*float(np.mean([gt[i] in c for i,c in zip(ix,cs)])),mean_candidates=float(np.mean([len(c) for c in cs])))
        if m in times:
            t=times[m][ix];v.update(mean_ms=float(t.mean()),p95_ms=float(np.percentile(t,95)))
        return v
    def cohort(ix,boot):
        results={m:metrics(ix,m) for m in methods};contrasts={}
        if boot:
            groups=sorted({rows[i]['group'] for i in ix})
            gmap={g:i for i,g in enumerate(groups)}
            ids=np.array([gmap[rows[i]['group']] for i in ix])
            count=np.bincount(ids);chars=np.bincount(ids,weights=lens[ix])
            draw=np.random.default_rng(40607).integers(0,len(groups),(draws,len(groups)))
            den=count[draw].sum(1);chden=chars[draw].sum(1)
            def summed(v):return np.bincount(ids,weights=v)[draw].sum(1)
            def ci(v):return np.percentile(v,[2.5,97.5]).tolist()
        for m in methods:
            if m=='final':continue
            a,b=err['final'][ix],err[m][ix]
            acc=(a==0).astype(int)-(b==0).astype(int);ed=a-b
            d=dict(delta_accuracy_pp=float(100*acc.mean()),delta_cer_pp=float(100*ed.sum()/lens[ix].sum()),rescue=int((acc==1).sum()),regression=int((acc==-1).sum()))
            if boot:d.update(accuracy_ci_pp=ci(100*summed(acc)/den),cer_ci_pp=ci(100*summed(ed)/chden))
            if m in times:
                a,b=times['final'][ix],times[m][ix]
                d.update(speedup_control_over_final=float(b.mean()/a.mean()),delta_mean_ms=float(a.mean()-b.mean()))
                if boot:d['speedup_ci']=ci(summed(b)/summed(a))
            contrasts[m]=d
        return dict(results=results,final_minus_control=contrasts)
    overall=cohort(np.arange(len(rows)),True)
    strata={}
    for bucket in sorted({r['bucket'] for r in rows}):
        ix=np.array([i for i,r in enumerate(rows) if r['bucket']==bucket])
        strata[bucket]=cohort(ix,False)
        for view in sorted({rows[i]['view'] for i in ix}):
            strata[bucket+':'+view]=cohort(np.array([i for i in ix if rows[i]['view']==view]),False)
    long_ix=np.array([i for i,r in enumerate(rows) if r['bucket'].startswith('long_')])
    if len(long_ix):strata['long_all']=cohort(long_ix,True)
    return dict(n=len(rows),groups=len({r['group'] for r in rows}),bootstrap_draws=draws,overall=overall,strata=strata,
       contrasts={'s2_aug_final':'Original latest final with S2_AUG, independently timed on identical pixels', 'symmetric_single':'Restore repeated heterogeneous local evidence while fixing R3 single-view and frozen final policy',
                  'global_only':'Remove both SCOPE paths, R9, spatial reconstruction and spatial scoring; preserve full-image specialists, full-image beam candidates, calibration and final coefficients',
                  'no_verifier':'Identical final candidate pool; return calibrated MAP anchor, nested timing',
                  'exact_only':'Same pool and exact utility only; no separate timing',
                  'pairwise_edit':'Same pool and separately frozen edit ranker; no separate timing',
                  'mbr':'Same pool and posterior; no separate timing'},
       caveats=['Ablations change inputs to the frozen verifier; measure deployed-pipeline dependence, not refit-optimal comparison.',
                'Global-only is a bundled spatial pathway ablation, not isolation of R9 alone.',
                'Individual paired marginal CIs; no multiple-comparison correction.',
                'No-verifier time is nested, not an independently timed model.',
                'V2 cohort already inspected; missing long-text coverage and upstream overlap remain.'])
