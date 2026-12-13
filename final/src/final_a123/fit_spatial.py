"""Refit on sealed training evidence only, fixed original SCERV objective."""
from collections import Counter
import hashlib,json,copy
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression,Ridge
from rapidfuzz.distance.Levenshtein import distance
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def fit_policy(records,labels,template,expected_n=1500,expected_groups=750):
    assert len(records)==len({r['key'] for r in records})==expected_n
    assert all(r['partition']=='train' for r in records)
    assert set(labels)=={r['key'] for r in records}
    groups=Counter(r['group'] for r in records);assert len(groups)==expected_groups
    xx=[]; yy=[]; dd=[]; ww=[]
    for r in records:
        g=labels[r['key']];assert isinstance(g,str) and g
        a=r['anchor'];c=r['candidates'];assert len(c)==len(set(c)) and a in c
        cand=[y for y in c if y!=a]
        x=np.asarray(r['features'],dtype=np.float64).reshape(-1,118)
        assert len(x)==len(cand) and np.isfinite(x).all()
        assert hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()==r['feature_hash']
        if not cand:continue
        n=len(cand)
        xx.append(x);yy.extend(1 if y==g else 2 if a==g else 0 for y in cand)
        dd.extend((distance(a,g)-distance(y,g))/len(g) for y in cand)
        ww.extend([1/(len(groups)*groups[r['group']]*n)]*n)
    X=np.concatenate(xx);Y=np.asarray(yy);D=np.asarray(dd);W=np.asarray(ww);W/=W.sum()
    assert list(np.unique(Y))==[0,1,2]
    mu=W@X;sd=np.maximum(np.sqrt(W@((X-mu)**2)),1e-5);X=(X-mu)/sd
    e=LogisticRegression(C=100.,solver='lbfgs',max_iter=2000,tol=1e-7).fit(X,Y,sample_weight=W)
    ch=Ridge(alpha=.01).fit(X,D,sample_weight=W)
    assert list(e.classes_)==[0,1,2] and max(e.n_iter_)<2000
    policy={k:copy.deepcopy(template[k]) for k in ('method','policy','reference_comparator_policies','features','classes')}
    policy.update(scope='P2A training-only refit; validation exposed for engineering selection',n=len(records),groups=len(groups),selection='Fixed original SCERV decision gate; no validation tuning')
    policy.update(mean=mu.tolist(),scale=sd.tolist(),exact_coef=e.coef_.tolist(),exact_intercept=e.intercept_.tolist(),character_coef=ch.coef_.tolist(),character_intercept=float(ch.intercept_))
    assert policy['policy']==[0.,.5,0.] and policy['features']==118
    return policy,dict(n=len(records),groups=len(groups),pairs=len(X),classes=dict(Counter(map(str,Y))),logistic_iterations=int(max(e.n_iter_)))
def fit_sealed(path,seal,labels,template):
    path=Path(path)
    assert sha(path)==seal
    rs=[json.loads(x) for x in path.read_text().splitlines() if x.strip()]
    policy,report=fit_policy(rs,labels,template)
    policy['training_features_sha256']=seal
    return policy,report
