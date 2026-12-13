import json, hashlib, zipfile, math, sys
from pathlib import Path
from collections import defaultdict,Counter
import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein as Lev
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

RICH=['mean_group_delta','relative_length_delta','median_group_delta','min_group_delta','max_group_delta','std_group_delta','fraction_positive_groups','mean_frame_normalized_delta','mean_scale_disagreement','relative_edit_distance','base_mean_ctc','candidate_mean_ctc']
EVIDENCE=[x for x in RICH if x not in ('relative_length_delta','relative_edit_distance','base_mean_ctc','candidate_mean_ctc')]
METHODS=['v4','global_ctc','r7_refit','centered_all','centered_evidence','matched_contrast','balanced_anchor_contrast']
ALPHA=10.0 # Same selected R7 multi-view ridge regularization, no LTB selection.

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load_jsonl(path):return [json.loads(l) for l in Path(path).open() if l.strip()]
def readcsv(p):return pd.read_csv(p,keep_default_na=False)
def prepare(r,gt,cols):
    b=r['v4']; fs=r['features'];
    if not fs:return None
    assert len({f['y'] for f in fs})==len(fs)
    ix=next(i for i,f in enumerate(fs) if f['y']==b)
    X=np.array([[f[k] for k in cols] for f in fs],float); assert np.isfinite(X).all()
    X-=X[ix].copy(); ys=[f['y'] for f in fs]; Y=np.array([Lev.distance(b,gt)-Lev.distance(y,gt) for y in ys],float)
    return X,Y,np.array([len(y)-len(b) for y in ys]),ix

def solve(train,labels,cols,mode):
    # Exact weighted least squares; pair matrices are accumulated analytically.
    # Every image contributes equal weight within each component. Exact length
    # matched pairs use all unordered pairs, including equal-utility pairs.
    d=len(cols); mats={k:[np.zeros((d,d)),np.zeros(d),0] for k in ['anchor','contrast']}; counts=Counter()
    for r in train:
        p=prepare(r,labels[r['id']],cols)
        if p is None:continue
        X,Y,L,ix=p; mask=np.arange(len(Y))!=ix
        if not mask.any():continue
        xx=X[mask]; yy=Y[mask]; ll=L[mask]
        if mode=='balanced_anchor_contrast':
            groups=[np.flatnonzero(np.sign(ll)==s) for s in [-1,0,1]];groups=[g for g in groups if len(g)]
            w=np.zeros(len(ll))
            for g in groups:w[g]=1/(len(groups)*len(g))
        else:w=np.full(len(ll),1/len(ll))
        mats['anchor'][0]+=(xx*w[:,None]).T@xx; mats['anchor'][1]+=(xx*w[:,None]).T@yy; mats['anchor'][2]+=1
        # Include the baseline as a length-matched candidate for same-length contrasts.
        cm=np.zeros((d,d));cv=np.zeros(d);ng=0
        for l in np.unique(L):
            sel=L==l; a=X[sel]; b=Y[sel]; n=len(a)
            if n<2:continue
            # Uniform ordered distinct pairs: E[(x_i-x_j)(x_i-x_j)^T].
            ac=a-a.mean(0);bc=b-b.mean(); cm+=2*ac.T@ac/(n-1);cv+=2*ac.T@bc/(n-1);ng+=1
            counts['pairs']+=n*(n-1)//2;counts['informative_pairs']+=int((n*n-sum(v*v for v in Counter(b).values()))//2)
        if ng:mats['contrast'][0]+=cm/ng;mats['contrast'][1]+=cv/ng;mats['contrast'][2]+=1
    A,b,n=mats['anchor']; C,e,k=mats['contrast'];assert n and k
    if mode=='matched_contrast': M,v=C*n/k,e*n/k
    elif mode=='balanced_anchor_contrast':M,v=(A+C*n/k)/2,(b+e*n/k)/2
    else:M,v=A,b
    # Scaling from training second moments only; no intercept, anchor score=0.
    scale=np.sqrt(np.maximum(np.diag(M)/n,0));scale[scale==0]=1
    beta=np.linalg.solve(M/scale[:,None]/scale[None,:]+ALPHA*np.eye(d),v/scale)/scale
    assert np.isfinite(beta).all()
    return dict(cols=cols,beta=beta.tolist(),mode=mode,training_images=n,contrast_images=k,**counts)

def select(r,model):
    b=r['v4']; fs=r['features'];
    if not fs:return b
    cols=model['cols']; X=np.array([[f[k] for k in cols] for f in fs]); ix=next(i for i,f in enumerate(fs) if f['y']==b); X-=X[ix].copy()
    s=X@np.array(model['beta']);assert s[ix]==0
    return max(zip(fs,s),key=lambda t:(float(t[1]),t[0]['y']==b,t[0]['y']))[0]['y']

def main(root,out):
    root=Path(root);out=Path(out);out.mkdir(parents=True,exist_ok=True)
    # Original archive integrity and declared hashes.
    for sealfile in ['model_seal.json','ltb_blind_seal.json']:
        seal=json.loads((root/sealfile).read_text()); print(sealfile,seal)
        for name,h in seal.items():
            if isinstance(h,str) and len(h)==64 and (root/name).is_file():assert sha(root/name)==h
            if isinstance(h,dict):
                for fn,hh in h.items():
                    if isinstance(hh,str) and len(hh)==64 and (root/fn).is_file():assert sha(root/fn)==hh
    synth=load_jsonl(root/'synthetic_features_blind.jsonl');manifest=readcsv(root/'synthetic_manifest.csv').set_index('id');assert manifest.index.is_unique
    train=[r for r in synth if r['split']=='train'];val=[r for r in synth if r['split']=='val'];assert len(train)==512 and len(val)==128
    labels=manifest.loc[[r['id'] for r in train],'gt'].to_dict();assert set(labels)=={r['id'] for r in train}
    assert set(manifest.loc[manifest.split=='train','font_sha256']).isdisjoint(manifest.loc[manifest.split=='val','font_sha256'])
    models={m:solve(train,labels,RICH if m=='centered_all' else EVIDENCE,m) for m in METHODS[3:]}
    X=[];Y=[];W=[]
    for r in train:
        fs=r['features'];g=labels[r['id']];b=r['v4'];d=Lev.distance(b,g)
        for f in fs:X.append([f[k] for k in RICH]);Y.append(d-Lev.distance(f['y'],g));W.append(1/len(fs))
    orig=make_pipeline(StandardScaler(),Ridge(alpha=ALPHA));orig.fit(X,Y,standardscaler__sample_weight=W,ridge__sample_weight=W)
    def preds(r):
        b=r['v4'];f=r['features'];z={'id':r['id'],'v4':b}
        if f:
            z['global_ctc']=max(f,key=lambda x:(x['candidate_mean_ctc'],x['y']==b,x['y']))['y']
            s=orig.predict([[x[k] for k in RICH] for x in f]);z['r7_refit']=max(zip(f,s),key=lambda x:(float(x[1]),x[0]['y']==b,x[0]['y']))[0]['y']
        else:z.update(global_ctc=b,r7_refit=b)
        z.update({m:select(r,model) for m,model in models.items()});return z
    def evaluate(rows,meta,cohort):
        results=[]; paired=[]
        for m in METHODS:
            g=rows['gt'].tolist();p=rows[m].tolist();b=rows.v4.tolist();d=np.array([Lev.distance(a,c) for a,c in zip(g,p)]);old=np.array([Lev.distance(a,c) for a,c in zip(g,b)]);ops=Counter(o.tag for a,c in zip(g,p) for o in Lev.editops(a,c));assert sum(ops.values())==d.sum()
            diff=(d==0).astype(int)-(old==0).astype(int); growth=np.array([len(c)-len(a) for a,c in zip(b,p)])
            results.append(dict(cohort=cohort,method=m,n=len(rows),correct=int((d==0).sum()),accuracy=float((d==0).mean()),CER=float(d.sum()/sum(map(len,g))),errors=int(d.sum()),rescued=int((diff==1).sum()),regressed=int((diff==-1).sum()),S=ops['replace'],D=ops['delete'],I=ops['insert'],longer=int((growth>0).sum()),shorter=int((growth<0).sum()),better_ED=int((d<old).sum()),worse_ED=int((d>old).sum())))
        return results
    vp=pd.DataFrame([preds(r) for r in val]);vp=vp.merge(manifest[['gt']].reset_index(),on='id',validate='one_to_one');vmetrics=evaluate(vp,None,'synthetic_val')
    # Select only from new variants and V4, on synthetic validation only, using exact accuracy then CER then fixed name.
    chosen=min([r for r in vmetrics if r['method'] in ['v4']+METHODS[3:]],key=lambda r:(-r['correct'],r['CER'],r['method']))['method']
    (out/'model_lock.json').write_text(json.dumps(dict(alpha=ALPHA,models=models,selected=chosen,selection='synthetic validation exact accuracy, then CER, then method name; reused R7 validation; exploratory only',input_manifest_sha=sha(root/'synthetic_manifest.csv'),input_features_sha=sha(root/'synthetic_features_blind.jsonl')),indent=2));vp.to_csv(out/'synthetic_val_predictions.csv',index=False)
    # No LTB labels have been read by this script before locking the model and validation selection.
    blind=readcsv(root/'ltb_predictions_blind.csv');assert 'gt' not in blind.columns; assert blind.id.is_unique
    ltb=load_jsonl(root/'ltb_hypothesis_features_blind.jsonl');bases=blind.set_index('id')['v4'].to_dict(); assert set(bases)=={r['id'] for r in ltb}
    lp=pd.DataFrame([preds(dict(r,v4=bases[r['id']])) for r in ltb]); assert len(lp)==439
    check=lp.merge(blind,on='id',suffixes=('','_orig'),validate='one_to_one'); assert (check.v4==check.v4_orig).all() and (check.global_ctc==check.global_ctc_orig).all() and (check.r7_refit==check.learned_multiview).all()
    lp.to_csv(out/'ltb_predictions_blind.csv',index=False);(out/'prediction_seal.json').write_text(json.dumps({'model_lock_sha256':sha(out/'model_lock.json'),'predictions_sha256':sha(out/'ltb_predictions_blind.csv')},indent=2))
    scored=readcsv(root/'ltb_predictions_scored.csv');d=lp.merge(scored[['id','gt','bucket','hash_control','target']],on='id',validate='one_to_one'); assert len(d)==439
    metrics=vmetrics+evaluate(d,None,'all')+evaluate(d[d.hash_control],None,'hash')+evaluate(d[d.target],None,'target')
    for b in ['26-35','36-55','56+']:metrics+=evaluate(d[d.hash_control & (d.bucket==b)],None,'hash_'+b)
    d.to_csv(out/'ltb_predictions_scored.csv',index=False);pd.DataFrame(metrics).to_csv(out/'metrics.csv',index=False)
    print('SELECTED_ON_SYNTHETIC',chosen);print(pd.DataFrame(metrics).query("cohort in ['hash','synthetic_val']").to_string(index=False));print('R8_COMPLETE',len(d))
if __name__=='__main__':main(sys.argv[1],sys.argv[2])
