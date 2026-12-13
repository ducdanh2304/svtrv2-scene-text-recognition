import numpy as np
from rapidfuzz.distance.Levenshtein import distance
from scipy.special import softmax
import reliability as m

def valid(a,j):return a is not None and a[j] is not None and np.isfinite(a[j])

def pairvec(a,i,j,ni,nj):
 u,v=valid(a,i),valid(a,j);x=a[i] if u else 0.;y=a[j] if v else 0.
 return [float(u),float(v),float(u and v),np.clip(x/ni,-50,0),np.clip(y/nj,-50,0),np.clip((y-x)/max(ni,nj),-50,50) if u and v else 0.,np.clip(y/nj-x/ni,-50,50) if u and v else 0.]

def viewvec(t,k,i,j,ni,nj):
 w=np.asarray(t['view_weights'],float);aa=t['view_masses'][k];assert len(w)==len(aa)
 if not len(w):return [0.]*9
 w=w/max(w.sum(),1e-12);x=np.array([valid(a,i) for a in aa]);y=np.array([valid(a,j) for a in aa]);both=x&y;q=np.array([np.clip((a[j]-a[i])/max(ni,nj),-50,50) if ok else 0. for a,ok in zip(aa,both)]);den=w@both;mu=w@q/max(den,1e-12)
 return [w@x,w@y,den,w@(both&(q>1e-8)),w@(both&(q< -1e-8)),mu,np.sqrt(w@((q-mu)**2*both)/max(den,1e-12)),min(q[both]) if both.any() else 0.,max(q[both]) if both.any() else 0.]

def make(raw,cal,domain):
 r=m.prepare(raw,"",cal,False);t=raw['trace'];b=raw['baseline'];c=r['c'];assert c==t['candidates'];assert r['baseline'] in c;i=c.index(r['baseline']);ni=max(1,len(c[i]));nom=[None if b['pred'][k] is None else m.norm(b['pred'][k]) for k in ('b0','motion','fuse','scope','scope_s2')]+[None if b['r9']['r9'] is None else m.norm(b['r9']['r9'])];X=[];V=[];J=[]
 for j,y in enumerate(c):
  if j==i:continue
  nj=max(1,len(y));f=[np.log1p(len(c[i])),np.log1p(len(y)),np.log(nj/ni),distance(c[i],y)/max(ni,nj),np.log1p(b['crops']),float(b['spatial_used'])]+[float(q==a) for a in nom for q in (c[i],y)]
  for table in (t['raw_full'],t['raw_spatial']):
   for a in table:f+=pairvec(a,i,j,ni,nj)
  X.append(f);V.append([v for k in range(4) for v in viewvec(t,k,i,j,ni,nj)]);J.append(j)
 r.update(domain=domain,key=raw['key'],J=J,X=np.array(X).reshape(-1,74),V=np.array(V).reshape(-1,36));return r

def features(r,c):
 masks=[];ext=[];i=r['c'].index(r['baseline'])
 for j in r['J']:
  if c is None: masks.append([0.,0.,0.]);ext.append([0.]*12);continue
  assert c['candidates']==r['c'] and c['baseline']==r['baseline']
  a,b=[c['candidate_evidence'][r['c'][k]] for k in (i,j)]
  v=np.array([x['log_ctc'] for x in a['views']],float);w=np.array([x['log_ctc'] for x in b['views']],float);both=np.isfinite(v)&np.isfinite(w);ni=max(1,len(r['c'][i]));nj=max(1,len(r['c'][j]));masks.append([1.,float(np.isfinite(v).all()),float(np.isfinite(w).all())]);
  ds=np.clip((w[both]-v[both])/max(ni,nj),-50,50);gs=np.array([x['group'] for x in c['view_meta']]);gd=[ds[gs[both]==g].mean() for g in sorted(set(gs[both]))];
  def cov(t):return float(np.mean(np.array(t['coverage'])>0)) if t['coverage'] else 1.
  def overlap(t):return float(np.mean(np.array(t['coverage'])>1)) if t['coverage'] else 0.
  ext.append([float(np.isfinite(v).mean()),float(np.isfinite(w).mean()),float(both.mean()),float(np.mean(gd)) if gd else 0.,float(np.min(gd)) if gd else 0.,float(np.max(gd)) if gd else 0.,float(np.std(gd)) if gd else 0.,float(np.mean(np.array(gd)>0)) if gd else 0.,cov(a),cov(b),overlap(a),overlap(b)])
 r['mask_r9']=np.array(masks).reshape(-1,3);r['ext_r9']=np.array(ext).reshape(-1,12)

def design(r):
 return np.column_stack([r['X'],r['V'],r['mask_r9'],r['ext_r9'][:,3:8]])

def infer(raw,cap,cal,policy):
 r=make(raw,cal,'blind');features(r,cap if cap.get('available') else None)
 x=design(r);assert x.shape==(len(r['J']),118) and np.isfinite(x).all()
 assert policy['classes']==[0,1,2] and policy['features']==118 and policy['policy']==[0.,.5,0.]
 pred={'baseline':r['baseline'],'uniform':r['c'][int(r['P'].sum(0).argmax())]}
 for key in ('exact','dual','strict_guard'):
  cfg=policy['reference_comparator_policies'][key];t,a,g=cfg
  if len(x):
   xx=(x-np.asarray(policy['mean']))/np.asarray(policy['scale']);q=softmax(xx@np.asarray(policy['exact_coef']).T+np.asarray(policy['exact_intercept']),axis=1);e=q[:,1]-q[:,2];c=xx@np.asarray(policy['character_coef'])+policy['character_intercept'];ok=e>t
   if g is not None:ok &= c>=g
   j=int(np.argmax(np.where(ok,e+a*np.clip(c,-1,1),-np.inf))) if ok.any() else None
   pred[key]=r['c'][r['J'][j]] if j is not None else r['baseline']
  else:pred[key]=r['baseline']
 return pred,x
