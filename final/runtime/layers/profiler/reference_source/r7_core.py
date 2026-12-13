import math, json, hashlib
from collections import defaultdict
import numpy as np
from rapidfuzz.distance import Levenshtein as Lev
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import r6_core as R6
import r5_core as R5

SIMPLE=['mean_group_delta','relative_length_delta']
RICH=SIMPLE+['median_group_delta','min_group_delta','max_group_delta','std_group_delta','fraction_positive_groups','mean_frame_normalized_delta','mean_scale_disagreement','relative_edit_distance','base_mean_ctc','candidate_mean_ctc']

def pool_from_views(base,ref,ps,vs):
    old={base,ref}|{ref[:p.start]+p.new+ref[p.end:] for p in ps}
    spatial=[(a,b,q,R5.runs(q,a,b)) for a,b,g,q in vs]
    _,oc=R5.partition(spatial,True); _,oe=R5.partition(spatial,False); po=R5.pool(spatial)
    if any(y is None for y in (oc,oe,po)):return None
    return sorted(old|{oc,oe,po}|set(R6.paths(vs,128)))

def features(base,ref,xs,vs,pool):
    # Same deterministic projection and CTC as R6; no GT.
    assert base in pool and len(xs)==len(ref) and vs
    lo=min(a for a,b,g,q in vs); hi=max(b for a,b,g,q in vs); cache={}
    def view_scores(y):
        xx=R6.project(ref,y,xs,lo,hi); out=[]
        for k,(a,b,g,q) in enumerate(vs):
            s=''.join(c for c,x in zip(y,xx) if a<=x<=b); key=(k,s)
            if key not in cache:cache[key]=float(R6.ctc(q,np.array([R6.E[c] for c in s],np.int64)))
            out.append(cache[key])
        return np.array(out)
    bs=view_scores(base)
    if not np.isfinite(bs).all():return None
    groups=sorted({g for a,b,g,q in vs}); indices=[[k for k,v in enumerate(vs) if v[2]==g] for g in groups]; frames=np.array([len(v[-1]) for v in vs])
    def group_mean(x):return np.array([x[ix].mean() for ix in indices])
    bscore=float(group_mean(bs).mean()); out=[]
    for y in sorted(set(pool)):
        scores=view_scores(y)
        if not np.isfinite(scores).all():continue
        d=scores-bs; gd=group_mean(d); ys=float(group_mean(scores).mean()); den=max(1,len(base))
        row=dict(y=y,mean_group_delta=float(gd.mean()),relative_length_delta=(len(y)-len(base))/den,median_group_delta=float(np.median(gd)),min_group_delta=float(gd.min()),max_group_delta=float(gd.max()),std_group_delta=float(gd.std()),fraction_positive_groups=float((gd>0).mean()),mean_frame_normalized_delta=float(group_mean(d/frames).mean()),mean_scale_disagreement=float(np.mean([d[ix].std() for ix in indices])),relative_edit_distance=Lev.distance(y,base)/den,base_mean_ctc=bscore,candidate_mean_ctc=ys)
        assert all(math.isfinite(row[k]) for k in RICH)
        out.append(row)
    assert any(x['y']==base for x in out)
    return out

def choose(rows,base,model=None,cols=None):
    if not rows:return base
    if model is None: scores=np.array([r['candidate_mean_ctc'] for r in rows])
    else:scores=model.predict(np.array([[r[k] for k in cols] for r in rows]))
    return max(zip(rows,scores),key=lambda t:(float(t[1]),t[0]['y']==base,t[0]['y']))[0]['y']

def train(records,labels,cols,alpha):
    X=[];Y=[];weights=[]
    for r in records:
        gt=labels[r['id']];b=r['v4'];rows=r['features'];d=Lev.distance(b,gt)
        for row in rows:
            X.append([row[k] for k in cols]);Y.append(d-Lev.distance(row['y'],gt));weights.append(1/len(rows))
    assert len(X)>0 and any(y>0 for y in Y) and any(y<0 for y in Y),'Synthetic corpus lacks positive/negative edits; do not fit an uninformative verifier'
    model=make_pipeline(StandardScaler(),Ridge(alpha=alpha)); model.fit(np.array(X),np.array(Y),standardscaler__sample_weight=np.array(weights),ridge__sample_weight=np.array(weights));return model

def smoke():
    q=np.log(np.full((8,37),1/37.));vs=[(0,80,0,q),(0,80,0,q),(0,80,1,q)]
    f=features('ab','ab',[20.,60.],vs,['ab','a','ac','abc'])
    assert len(f)==4 and next(x for x in f if x['y']=='ab')['mean_group_delta']==0
    for y in ['ab','a','ac','abc']:
        assert np.isclose(next(x for x in f if x['y']==y)['candidate_mean_ctc'],R6.score(y,'ab',[20.,60.],vs,{}))
    assert choose(f,'ab')==R6.choose([r['y'] for r in f],{r['y']:r['candidate_mean_ctc'] for r in f},'ab')
    return True
