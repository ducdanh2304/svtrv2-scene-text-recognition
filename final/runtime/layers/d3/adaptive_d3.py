"""R16-D3: structural beam-necessity learning, development only.
No labels, dataset IDs, historical transcripts or unacquired beam outputs enter gate features.
"""
import math, hashlib
import numpy as np

FEATURE_NAMES=['frames0','frames2','frames3','seed_count','greedy_unique','nomination_unique','all_unique','greedy_max_distance','nomination_max_distance','empty_seed','length_mean','length_range','crop_log_ratio','n_views']+[f'{s}_{k}' for s in ('native','blur','art') for k in ('entropy','peak','margin','nonblank_peak','blank_fraction')]

def norm(x):return ''.join(c for c in str(x).lower() if c in 'abcdefghijklmnopqrstuvwxyz0123456789')
def distance(a,b):
    v=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        w=[i]
        for j,y in enumerate(b,1):w.append(min(w[-1]+1,v[j]+1,v[j-1]+(x!=y)))
        v=w
    return v[-1]
def maxdist(xs):
    return max((distance(a,b)/max(len(a),len(b),1) for i,a in enumerate(xs) for b in xs[:i]),default=0.)
def features(zs,greedy,nominations,crop_size,nviews,normalized_probs):
    gs=[norm(s) for s in greedy];ns=[norm(s) for s in nominations];ls=[len(s) for s in gs]
    x=[len(z) for z in zs]+[len(set(nominations+greedy)),len(set(gs)),len(set(ns)),len(set(gs+ns)),maxdist(gs),maxdist(ns),int(not all(gs)),float(np.mean(ls)),max(ls)-min(ls),math.log(max(crop_size[0],1)/max(crop_size[1],1)),nviews]
    for z in zs:
        p=np.asarray(normalized_probs(z),dtype=np.float64);assert p.ndim==2 and p.shape[1]>1 and len(p)>0 and np.isfinite(p).all() and (p>=0).all()
        p=p/np.maximum(p.sum(axis=1,keepdims=True),1e-300)
        peak=p.max(1);top2=np.partition(p,-2,axis=1)[:,-2:];nonblank=p.argmax(1)!=0
        x.extend([float((-p*np.log(np.maximum(p,1e-300))).sum(1).mean()/math.log(p.shape[1])),float(peak.mean()),float((top2.max(1)-top2.min(1)).mean()),float(peak[nonblank].mean()) if nonblank.any() else 0.,float((~nonblank).mean())])
    assert len(x)==len(FEATURE_NAMES) and np.isfinite(x).all();return [float(v) for v in x]

def variant_set(t,obs):return set([t,t.upper(),t.title()]+[s for s in obs if norm(s)==t])
def necessity(record,local_c,spatial_active):
    # If local winner is unchanged and every projected raw event set is unchanged,
    # this single view intervention preserves relevant discrete structure on the full path.
    # This is a full-path retrospective label, NOT an inference-time certificate.
    delta=[t for t in dict.fromkeys(local_c) if variant_set(t,record['seed_raw'])!=variant_set(t,record['full_raw'])] if spatial_active else []
    changed=record['seed_local']!=record['full_local']
    return dict(needed=bool(changed or delta or record['seed_local'] is None),local_changed=changed,variant_changed=bool(delta),variant_targets=delta)

def risk(policy,x):
    if policy.get('always_expand'):return 1.
    z=float(np.dot((np.asarray(x)-policy['mean'])/policy['scale'],policy['coef'])+policy['intercept']);return float(1/(1+math.exp(-max(-60.,min(60.,z)))))
def expand(mode,policy,x):
    if mode in ('full','capture'):return True
    if mode=='none':return False
    if mode=='consensus':return not (x[FEATURE_NAMES.index('all_unique')]==1 and x[FEATURE_NAMES.index('greedy_max_distance')]==0 and x[FEATURE_NAMES.index('nomination_max_distance')]==0 and not x[FEATURE_NAMES.index('empty_seed')])
    if mode=='learned':return policy.get('always_expand',False) or risk(policy,x)>=policy['threshold']
    raise ValueError(mode)

def fit_gate(records):
    from sklearn.model_selection import GroupKFold
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    x=np.asarray([r['features'] for r in records]);y=np.asarray([int(r['needed']) for r in records]);groups=np.asarray([r['source_group'] for r in records]);ng=len(set(groups))
    info=dict(n=len(records),positive=int(y.sum()),groups=ng,feature_names=FEATURE_NAMES,selection='grouped OOF on R16 train; zero missed structural-positive views; conservative fallback')
    # Explicit fallback if too few positive examples to support the diagnostic.
    if len(y)<40 or y.sum()<10 or (1-y).sum()<10 or ng<5:return dict(info,always_expand=True,reason='insufficient class/group support')
    def fit(a,b):
        s=StandardScaler().fit(a);m=LogisticRegression(C=1.,max_iter=1000,class_weight='balanced',random_state=406).fit(s.transform(a),b);return s,m
    oof=np.empty(len(y));folds=[]
    for tr,va in GroupKFold(n_splits=5).split(x,y,groups):
        if len(set(y[tr]))<2:return dict(info,always_expand=True,reason='single class in fold')
        s,m=fit(x[tr],y[tr]);oof[va]=m.predict_proba(s.transform(x[va]))[:,1];folds.append(dict(train=len(tr),test=len(va),positive=int(y[va].sum())))
    # Largest strict skip region below lowest OOF positive score. Not a guarantee on future data.
    threshold=float(oof[y==1].min());skipped=oof<threshold;assert not np.any(skipped & (y==1))
    s,m=fit(x,y)
    return dict(info,always_expand=not bool(skipped.any()),threshold=threshold,mean=s.mean_.tolist(),scale=s.scale_.tolist(),coef=m.coef_[0].tolist(),intercept=float(m.intercept_[0]),oof_skip=int(skipped.sum()),oof_missed=0,folds=folds,oof_scores=oof.tolist())

# Build a subclass from the exact locked implementation, without editing installed files.
def build_class(original):
    import inspect, textwrap
    s=inspect.getsource(original);s=s.replace('class GlobalEfficientR15(GlobalEfficient):','class GlobalAdaptiveD3(GlobalEfficientR15):',1)
    # Inherited predict_evidence keeps the original cache context; override only _batch_evidence.
    start=s.index('    def predict_evidence(');end=s.index('    def _batch_evidence(',start);s=s[:start]+s[end:]
    old='''                raw=[f.text,rp.text,wp.text]+rt
                for z in zs:
                    raw.append(LT.greedy_ctc(z,self.chars))
                    raw.extend(t for t,_,_ in beam_events(np.log(AX.normalized_probs(z,self.chars)),sp,beam_width=6,topk=5,nbest=3))
                raw=list(dict.fromkeys(raw+[ref if len(spans)==1 else LT.greedy_ctc(z0,self.chars)]))
                self.w.predict(crop); ar=self.w.score(raw)['scores']
                pred,_,_=mixture(raw,zs,self.chars,ar,normalizer=LT.normalize_ltb)'''
    new='''                nominations=[f.text,rp.text,wp.text]+rt
                greedy=[LT.greedy_ctc(z,self.chars) for z in zs]
                tail=ref if len(spans)==1 else greedy[0]
                seed=list(dict.fromkeys(nominations+greedy+[tail]))
                multi=len(spans)>1
                feat=d3_features(zs,greedy,nominations,crop.size,len(spans),lambda z: AX.normalized_probs(z,self.chars)) if multi else None
                mode=self.d3_mode
                do_beam=not multi or d3_expand(mode,self.d3_policy,feat)
                def generate():
                    raw=list(nominations)
                    for z,g in zip(zs,greedy):
                        raw.append(g)
                        raw.extend(t for t,_,_ in beam_events(np.log(AX.normalized_probs(z,self.chars)),sp,beam_width=6,topk=5,nbest=3))
                    return list(dict.fromkeys(raw+[tail]))
                raw=generate() if do_beam else seed
                self.w.predict(crop); ar=self.w.score(raw)['scores']
                try:
                    pred,_,_=mixture(raw,zs,self.chars,ar,normalizer=LT.normalize_ltb)
                except RuntimeError as exc:
                    if do_beam or str(exc)!='No supported candidate':raise
                    do_beam=True;raw=generate();self.w.predict(crop);ar=self.w.score(raw)['scores']
                    pred,_,_=mixture(raw,zs,self.chars,ar,normalizer=LT.normalize_ltb)
                if multi:
                    rec=dict(view_idx=view_idx,features=feat,expanded=do_beam,seed_count=len(seed),used_count=len(raw),seed_raw=seed,used_raw=raw,used_local=pred)
                    if mode=='capture':
                        if raw==seed:seed_pred=pred
                        else:
                            self.w.predict(crop);seed_ar=self.w.score(seed)['scores']
                            try:seed_pred,_,_=mixture(seed,zs,self.chars,seed_ar,normalizer=LT.normalize_ltb)
                            except RuntimeError as exc:
                                if str(exc)!='No supported candidate':raise
                                seed_pred=None
                        rec.update(full_raw=raw,full_local=pred,seed_local=seed_pred)
                    self.d3_records.append(rec)'''
    assert s.count(old)==1;s=s.replace(old,new)
    marker='            spatial=[None]*4; spatial_used=False';assert s.count(marker)==1;s=s.replace(marker,marker+'; d3_active=False')
    marker='                coords=[float(e.x) for e in events];weights=coverage_weights(spans,coords)';assert s.count(marker)==1;s=s.replace(marker,marker+'; d3_active=True')
    marker='            b,s,r,w=[average(f,p) for f,p in zip(full,spatial)]';assert s.count(marker)==1
    s=s.replace(marker,'''            if self.d3_mode=='capture' and len(spans)>1:
                for rec in self.d3_records:
                    lc=[project(norm(ref),t,coords,spans[rec['view_idx']]) for t in candidates] if d3_active else []
                    rec.update(d3_necessity(rec,lc,d3_active))
'''+marker)
    import sys
    env=dict(vars(sys.modules[original.__module__]));env.update(GlobalEfficientR15=original,d3_features=features,d3_expand=expand,d3_necessity=necessity)
    exec(compile(s,'<locked D3 derived implementation>','exec'),env)
    return env['GlobalAdaptiveD3'],s
