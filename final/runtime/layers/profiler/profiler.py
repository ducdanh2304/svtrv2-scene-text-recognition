"""Instrumentation only. Source ranges locked to exact archived R15 implementation."""
import contextlib, hashlib, inspect, textwrap, time, types, collections, math
from pathlib import Path
import numpy as np
EXPECTED='8f133f17e3b7faee80c01a4b96b0631cab2a84be458d9275cbded608e90bcc42'
# Inclusive file line ranges. No overlap; same execution order and original expressions.
STAGES=[(37,38,'scope_r9'),(39,39,'motion_full'),(40,40,'scope_s2'),(41,41,'native_full'),(43,47,'batch_s2_r3'),(48,50,'full_ar_nomination'),(51,68,'local_hypotheses'),(69,74,'stitch_and_global_pool'),(76,77,'full_ctc_scoring'),(78,79,'full_ar_scoring'),(80,94,'spatial_verification'),(95,101,'final_pooling')]
class Profile:
 def __init__(self,sync):
  self.sync=sync;self.times={};self.events=[];self.seen={};self.observation=None
 @contextlib.contextmanager
 def stage(self,name):
  self.sync();t=time.perf_counter()
  try:yield
  finally:self.sync();self.times[name]=self.times.get(name,0)+(time.perf_counter()-t)*1000
 @contextlib.contextmanager
 def observe_ar(self,worker,rgb_key):
  op,os=worker.predict,worker.score;hp='predict' in worker.__dict__;hs='score' in worker.__dict__
  def pred(im):
   key=rgb_key(im);t=time.perf_counter();result=op(im);self.observation=key
   self.events.append(dict(kind='predict',observation=key,ms=(time.perf_counter()-t)*1000))
   return result
  def score(strings):
   if self.observation is None:raise RuntimeError('No current AR observation')
   strings=list(strings);unique=list(dict.fromkeys(strings));t=time.perf_counter();result=os(strings);ms=(time.perf_counter()-t)*1000
   tab=result['scores'];key=self.observation;known=self.seen.setdefault(key,{})
   # A failed whole-request support test does not establish raw scores.
   valid=0;repeated=0;delta=0.
   if tab is not None:
    assert set(tab)==set(unique)
    for s,v in tab.items():
     if v is None:continue
     assert math.isfinite(v);valid+=1
     if s in known:repeated+=1;delta=max(delta,abs(v-known[s]))
     known[s]=v
   self.events.append(dict(kind='score',observation=key,ms=ms,requested=len(unique),valid=valid,repeated_valid=repeated,max_repeat_delta=delta,reason=result.get('reason'),supported_len=result.get('supported_len'),strings=unique,scores=tab))
   return result
  worker.predict=pred;worker.score=score
  try:yield
  finally:
   if hp:worker.predict=op
   else:del worker.predict
   if hs:worker.score=os
   else:del worker.score

def instrument_source(path):
 p=Path(path);data=p.read_bytes();assert hashlib.sha256(data).hexdigest()==EXPECTED,'R15 source changed'
 lines=data.decode().splitlines();assert lines[28].strip()=='def _batch_evidence(self,image):'
 out=[];by={a:(b,n) for a,b,n in STAGES};i=29
 while i<=105:
  if i in by:
   end,name=by[i];out.append('            with self._d1.stage('+repr(name)+'):')
   out.extend('    '+x if x.strip() else x for x in lines[i-1:end]);i=end+1
  else:out.append(lines[i-1]);i+=1
 return textwrap.dedent('\n'.join(out))+'\n'
def build_profiled(cls):
 p=inspect.getsourcefile(cls);ns=dict(vars(inspect.getmodule(cls)))
 code=instrument_source(p);exec(compile(code,p+'::R16D1','exec'),ns)
 return type('ProfiledR15',(cls,),{'_batch_evidence':ns['_batch_evidence']})

def parity(a,b):
 # R.e4 returns posterior, candidate order, text, native/expert predictions, R9 details and geometry flags.
 flags={k:a[k]==b[k] for k in ['text','candidates','pred','r9','crops','spatial_used']}
 pa,pb=np.asarray(a['posterior']),np.asarray(b['posterior']);delta=float(np.max(np.abs(pa-pb))) if pa.shape==pb.shape and pa.size else None
 flags['posterior']=delta is not None and delta<=2e-4
 if 'evidence' in a or 'evidence' in b:
  ae,be=a.get('evidence',{}),b.get('evidence',{})
  flags['raw_candidates']=ae.get('raw_candidates')==be.get('raw_candidates')
  for k in ['full_table','spatial_table','table']:
   xs,ys=ae[k],be[k]
   flags[k]=len(xs)==len(ys) and all((x is None and y is None) or (x is not None and y is not None and np.shape(x)==np.shape(y) and np.allclose(x,y,atol=2e-4,rtol=0)) for x,y in zip(xs,ys))
 return dict(flags=flags,max_posterior_delta=delta,passed=all(flags.values()))
