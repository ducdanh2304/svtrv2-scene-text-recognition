"""CPU stage. Read sealed blind records; only then join GT and fit on train."""
import json,math,collections,hashlib
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
from rapidfuzz.distance.Levenshtein import distance
from verify_d5 import feature,pool

def norm(s):return ''.join(c for c in str(s).lower() if c in 'abcdefghijklmnopqrstuvwxyz0123456789')
def fit(rows,labels):
    # Equal mass per source group, then per usable image, then per contrast.
    groups=collections.defaultdict(list)
    for r in rows:
        t=r['trace'];c=t['candidates'];g=labels[r['key']]
        if not g or g not in c or len(c)<2:continue
        i=c.index(g);x=[feature(t,i,j) for j in range(len(c)) if i!=j]
        groups[r['source_group']].append(x)
    X=[];W=[]
    for rr in groups.values():
        for xs in rr:
            X.extend(xs);W.extend([1/len(rr)/len(xs)]*len(xs))
    if len(groups)<20:return np.zeros(26),dict(status='INSUFFICIENT_SUPPORT',groups=len(groups),pairs=len(X))
    X=np.asarray(X);W=np.asarray(W);W/=W.sum();scale=np.maximum(np.sqrt((W[:,None]*X**2).sum(0)),.1);A=X/scale
    # Symmetric positive and negative pairs, no intercept, fixed ridge.
    def objective(b):
        q=A@b;return float(W@np.logaddexp(0,-q)+.05*(b@b)),A.T@(W*(expit(q)-1))+.1*b
    result=minimize(objective,np.zeros(A.shape[1]),jac=True,method='L-BFGS-B')
    assert result.success and np.isfinite(result.x).all(),result.message
    return result.x/scale,dict(status='FIT',groups=len(groups),pairs=len(X),loss=float(result.fun),ridge=.05)

def audit(r,cal):
    t=r['trace'];c=t['candidates'];n=len(c);p=pool(t,cal,list(range(n)))
    assert p is not None and np.allclose(p,r['baseline']['posterior'],rtol=1e-6,atol=1e-8),r['key']
    flips=0;tested=0;top_changes=0;skipped=0;baseline=int(np.argmax(p))
    for k in range(n):
        if n<3:break
        ids=[j for j in range(n) if j!=k];q=pool(t,cal,ids)
        if q is None:skipped+=1;continue
        # Strict pair order reversal; ties excluded. No new observations.
        for a,i in enumerate(ids):
            for b in range(a+1,len(ids)):
                j=ids[b];d=p[i]-p[j];e=q[a]-q[b]
                if abs(d)>1e-10 and abs(e)>1e-10:tested+=1;flips+=int(d*e<0)
        if k!=baseline:top_changes+=int(ids[int(np.argmax(q))]!=baseline)
    return dict(tested=tested,flips=flips,top_changes=top_changes,support_skips=skipped)

def predict(r,coef,threshold):
    t=r['trace'];c=t['candidates'];a=c.index(r['baseline']['text']);scores=[float(expit(feature(t,i,a)@coef)) if i!=a else .5 for i in range(len(c))]
    i=max(range(len(c)),key=lambda i:(scores[i],i==a,-i));return c[i] if scores[i]>threshold else c[a]

def main(out,labels_path,cal):
    out=Path(out);seal=json.loads((out/'capture_seal.json').read_text());assert all(hashlib.sha256((out/k).read_bytes()).hexdigest()==v for k,v in seal.items())
    labels={r['key']:norm(r['gt']) for r in map(json.loads,Path(labels_path).read_text().splitlines())};assert len(labels)==528
    rows={s:[json.loads(x) for x in (out/(s+'_blind.jsonl')).read_text().splitlines()] for s in ['train','val']};assert list(map(len,rows.values()))==[395,133]
    assert not ({r['source_group'] for r in rows['train']}&{r['source_group'] for r in rows['val']})
    coef,meta=fit(rows['train'],labels)
    (out/'frozen_verifier.json').write_text(json.dumps(dict(coef=coef.tolist(),fit=meta,thresholds=[.5,.8],selection='Both thresholds fixed before evaluation; no selection on val. Primary .8.',capture_seal=seal),indent=2))
    diag=[];metrics=[];ci=[]
    for split,rr in rows.items():
        for r in rr:
            gt=labels[r['key']];t=r['trace'];c=t['candidates'];base=r['baseline']['text'];a=c.index(base);g=c.index(gt) if gt and gt in c else None
            evidence=[]
            if g is not None and g!=a:
                for x in t['raw_full']+t['raw_spatial']:
                    evidence.append(None if x is None or x[g] is None or x[a] is None else float(x[g]-x[a]))
            diag.append(dict(key=r['key'],split=split,source_group=r['source_group'],dataset=r['dataset'],condition=r['condition'],gt=gt,baseline=base,coverage=g is not None,raw_gt_vs_anchor=evidence,**audit(r,cal),pair50=predict(r,coef,.5),pair80=predict(r,coef,.8)))
        d=[x for x in diag if x['split']==split and x['gt']];den=sum(len(x['gt']) for x in d)
        for arm in ('baseline','pair50','pair80'):
            err=np.array([distance(x[arm],x['gt']) for x in d]);b=np.array([distance(x['baseline'],x['gt']) for x in d]);metrics.append(dict(split=split,arm=arm,n=len(d),accuracy=100*float((err==0).mean()),cer=100*int(err.sum())/den,coverage=100*sum(x['coverage'] for x in d)/len(d),rescue=int(((err==0)&(b>0)).sum()),regression=int(((err>0)&(b==0)).sum())))
            if split=='val' and arm!='baseline':
                gr=collections.defaultdict(lambda:np.zeros(4))
                for x,e,z in zip(d,err,b):gr[x['source_group']]+= [int(e==0)-int(z==0),1,int(e-z),len(x['gt'])]
                mat=np.array(list(gr.values()));rng=np.random.default_rng(406165);v=mat[rng.integers(0,len(mat),(5000,len(mat)))].sum(1);ci.append(dict(arm=arm,groups=len(mat),accuracy_delta_ci95=np.percentile(100*v[:,0]/v[:,1],[2.5,97.5]).tolist(),cer_delta_ci95=np.percentile(100*v[:,2]/v[:,3],[2.5,97.5]).tolist()))
    (out/'diagnostic.jsonl').write_text(''.join(json.dumps(r,allow_nan=False)+'\n' for r in diag));(out/'metrics.json').write_text(json.dumps(metrics,indent=2));(out/'paired_ci.json').write_text(json.dumps(ci,indent=2))
    print(json.dumps(metrics,indent=2),flush=True)
