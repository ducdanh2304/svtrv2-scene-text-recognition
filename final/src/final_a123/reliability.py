"""Fixed-pool, spatial-first reliability calibration; no test labels in fit/predict."""
import numpy as np
from collections import Counter
from scipy.optimize import minimize
from scipy.special import softmax
from rapidfuzz.distance.Levenshtein import distance

def norm(x): return ''.join(c for c in str(x).lower() if c in 'abcdefghijklmnopqrstuvwxyz0123456789')
def tables(r,cal):
 t=r['trace'];p=[s if s is not None else f for f,s in zip(t['full_table'],t['spatial_table'])];art=[np.array(x,float) for x in p[2:] if x is not None];p=p[:2]+[np.mean(art,axis=0) if art else None];P=[];A=[]
 for x,temp in zip(p,cal['temperatures']):
  A.append(x is not None)
  if x is None:P.append(np.zeros(len(t['candidates'])));continue
  with np.errstate(divide='ignore'):P.append(softmax(np.log(np.asarray(x,float))/temp))
 P=np.asarray(P);A=np.array(A);w=np.array(cal['weights'])*A;assert A.any();q=w@P/w.sum();assert np.allclose(q,r['baseline']['posterior'],rtol=1e-6,atol=1e-8),r['key'];assert t['candidates'][q.argmax()]==r['baseline']['text'],r['key'];return P,A

def image_features(im):
 import cv2
 a=np.asarray(im.convert('L'),dtype=float)/255.;gx=cv2.Sobel(a,cv2.CV_64F,1,0,ksize=3);gy=cv2.Sobel(a,cv2.CV_64F,0,1,ksize=3);ex,ey,xy=np.mean(gx*gx),np.mean(gy*gy),np.mean(gx*gy);lap=cv2.Laplacian(a,cv2.CV_64F);eps=1e-12
 return [float(x) for x in [np.log1p(im.width),np.log1p(im.height),a.std(),np.log(ex+ey+eps),np.log(np.mean(lap*lap)+eps),np.log(ex+eps)-np.log(ey+eps),xy/(ex+ey+eps)]]

def prepare(r,gt,cal,use_image):
 P,A=tables(r,cal);c=r['trace']['candidates'];tops=P.argmax(1);f=[]
 for k,p in enumerate(P):
  if not A[k]:f.append([0.]*5);continue
  s=np.sort(p);ent=-np.sum(p[p>0]*np.log(p[p>0]))/max(np.log(len(c)),1e-12);agree=sum(A[j] and tops[j]==tops[k] for j in range(3) if j!=k)/max(1,A.sum()-1)
  f.append([s[-1],s[-1]-(s[-2] if len(s)>1 else 0),ent,agree,np.log1p(len(c[tops[k]]))])
 x=np.asarray(f);g=np.array([np.log1p(r['baseline']['crops']),float(r['baseline']['spatial_used'])]+(r['image_features'] if use_image else []));return dict(key=r['key'],group=r['source_group'],gt=norm(gt),baseline=r['baseline']['text'],c=c,P=P,A=A,x=x,g=g,stratum=r.get('stratum',r.get('dataset','')))

def stats(rows):
 x=np.concatenate([r['x'][r['A']] for r in rows]);g=np.stack([r['g'] for r in rows]);return [x.mean(0),np.maximum(x.std(0),1e-6),g.mean(0),np.maximum(g.std(0),1e-6)]
def design(r,S,conditional):
 I=np.eye(3)
 if not conditional:return I
 mx,sx,mg,sg=S;g=(r['g']-mg)/sg;return np.concatenate([I,(r['x']-mx)/sx,(I[:,:,None]*g[None,None,:]).reshape(3,-1)],axis=1)
def fit(rows,lam,conditional):
 rows=[r for r in rows if r['gt'] in r['c'] and np.any(r['P'][:,r['c'].index(r['gt'])]>0)];assert len({r['group'] for r in rows})>=5
 S=stats(rows);D=np.stack([design(r,S,conditional) for r in rows]);A=np.stack([r['A'] for r in rows]);Y=np.stack([r['P'][:,r['c'].index(r['gt'])] for r in rows]);cnt=Counter(r['group'] for r in rows);W=np.array([1/cnt[r['group']]/len(cnt) for r in rows]);
 def obj(w):
  a=np.where(A,D@w,-np.inf);p=softmax(a,axis=1);m=np.maximum((p*Y).sum(1),1e-300);grad=p*(1-Y/m[:,None]);return -np.dot(W,np.log(m))+.5*lam*np.dot(w,w),np.einsum('i,ij,ijk->k',W,grad,D)+lam*w
 z=minimize(obj,np.zeros(D.shape[-1]),jac=True,method='L-BFGS-B',options={'maxiter':500,'ftol':1e-12});assert z.success,z.message
 return dict(w=z.x.tolist(),stats=[x.tolist() for x in S],conditional=conditional,lam=lam,n=len(rows))
def predict(r,m):
 D=design(r,[np.asarray(x) for x in m['stats']],m['conditional']);w=softmax(np.where(r['A'],D@np.asarray(m['w']),-np.inf));return w@r['P'],w

def nll(rows,m):
 vals=[(r['group'],-np.log(max(predict(r,m)[0][r['c'].index(r['gt'])],1e-300))) for r in rows if r['gt'] in r['c'] and r['P'][:,r['c'].index(r['gt'])].sum()>0];cnt=Counter(g for g,_ in vals);return sum(v/cnt[g] for g,v in vals)/len(cnt)
def select(rows,conditional):
 import hashlib
 groups=sorted({r['group'] for r in rows},key=lambda s:hashlib.sha256(('R19-fold:'+s).encode()).digest());fold={g:i%5 for i,g in enumerate(groups)};splits=[([r for r in rows if fold[r['group']]!=i],[r for r in rows if fold[r['group']]==i]) for i in range(5)];loss={}
 for lam in [0.001,0.01,0.1,1.,10.]:loss[lam]=float(np.mean([nll(v,fit(t,lam,conditional)) for t,v in splits]))
 lam=min(loss,key=lambda x:(loss[x],-x));return fit(rows,lam,conditional),loss

def metrics(rows,pred):
 e=np.array([distance(r['gt'],s) for r,s in zip(rows,pred)]);b=np.array([distance(r['gt'],r['baseline']) for r in rows]);chars=sum(len(r['gt']) for r in rows);n=len(rows);groups=sorted({r['group'] for r in rows});ix={g:i for i,g in enumerate(groups)};ids=[ix[r['group']] for r in rows];counts=np.bincount(ids);ch=np.bincount(ids,weights=[len(r['gt']) for r in rows]);de=(e==0).astype(int)-(b==0).astype(int);dc=e-b;draw=np.random.default_rng(19).integers(0,len(groups),(10000,len(groups)));ci=lambda x,y:np.percentile(100*np.bincount(ids,weights=x)[draw].sum(1)/y[draw].sum(1),[2.5,97.5]).tolist()
 return dict(n=n,groups=len(groups),correct=int((e==0).sum()),accuracy=100*float((e==0).mean()),cer=100*int(e.sum())/chars,errors=int(e.sum()),rescue=int((de==1).sum()),regression=int((de==-1).sum()),accuracy_delta_ci=ci(de,counts),cer_delta_ci=ci(dc,ch))

def report(rows,models):
 pred={'baseline':[r['baseline'] for r in rows],'uniform_calibrated':[r['c'][int(r['P'].sum(0).argmax())] for r in rows]};pred.update({k:[r['c'][int(predict(r,m)[0].argmax())] for r in rows] for k,m in models.items()});return {k:metrics(rows,v) for k,v in pred.items()},pred
