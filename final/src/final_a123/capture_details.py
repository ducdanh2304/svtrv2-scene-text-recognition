import numpy as np
from evidence_r9 import project_scores, verify_features
from pathlib import Path
import hashlib
def sha(p):
 with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def capture_details(cap,rec,pool,R7,R8,R6,model,out,i):
 if rec['status']!='live_replay':return dict(available=False,status=rec['status'])
 assert len(cap['cross'])==1
 ref,ps,views0=cap['cross'][0];xs=cap['xs'];vs=[(*v['span'],v['group'],v['logq']) for v in views0];base=rec['v4']
 orig=R7.pool_from_views(base,ref,ps,vs);assert orig is not None
 orig_f=R7.features(base,ref,xs,vs,orig);assert len(orig_f)==rec['finite_n'] and R8.select(dict(v4=base,features=orig_f),model)==rec['r9']
 query=sorted(set(pool)|{base});f=R7.features(base,ref,xs,vs,query);assert f is not None
 details=project_scores(ref,xs,vs,query,R6);n=verify_features(details,f,base,vs)
 prior={v['y']:v for v in orig_f}
 for v in f:
  if v['y'] in prior:assert all(np.isclose(v[k],prior[v['y']][k],rtol=0,atol=1e-7) for k in R7.RICH)
 raw_file=raw_sha256=None
 if out is not None:
  fn=out/'logq'/f'{i:04d}.npz';np.savez_compressed(fn,**{f'v{k}':q for k,(_,_,_,q) in enumerate(vs)})
  raw_file=str(fn.relative_to(out));raw_sha256=sha(fn)
 return dict(available=True,status=rec['status'],reference=ref,reference_coords=xs,view_meta=[dict(span=[float(a),float(b)],group=str(g),frames=len(q),dtype=str(q.dtype)) for a,b,g,q in vs],raw_file=raw_file,raw_sha256=raw_sha256,candidate_evidence=details,r7_features=f,feature_parity_n=n)
