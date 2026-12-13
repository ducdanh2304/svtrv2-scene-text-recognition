"""Run in the existing, fully prepared R16B E2E_final runtime (not raw repo)."""
import argparse,contextlib,hashlib,json,os,sys,time,csv,collections,traceback,zipfile
from pathlib import Path
from profiler import Profile,build_profiled,parity
P=Path(__file__).resolve().parent
def load(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p,x):
 p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,indent=2,allow_nan=False));tmp.replace(p)
def preflight(root):
 import importlib.util
 lock=load(P/'runtime_lock.json'); checks={}
 for name,h in lock['source_files'].items():
  mod='str_e2e.backends.'+Path(name).stem if name.startswith('backend/') else Path(name).stem
  spec=importlib.util.find_spec(mod);assert spec and spec.origin,mod
  assert sha(spec.origin)==h,('runtime source hash mismatch',mod,spec.origin)
  checks[mod]=spec.origin
 for name,h in lock['scope_files'].items():
  spec=importlib.util.find_spec(Path(name).stem);assert spec and spec.origin,name
  assert sha(spec.origin)==h,('SCOPE source hash mismatch',name,spec.origin)
  checks[Path(name).stem]=spec.origin
 assert sha(P/'r8_model_lock.json')==lock['r9_sha256'];assert sha(P/'global_calibration.locked.json')==lock['cal_sha256']
 return checks

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--root',required=True,type=Path);ap.add_argument('--out',required=True,type=Path);ap.add_argument('--smoke',action='store_true');a=ap.parse_args()
 root=a.root.resolve(strict=True);out=a.out.resolve();out.mkdir(parents=True,exist_ok=False);os.chdir(root)
 # Mirror R16B's existing PYTHONPATH; include actual runtime src and scripts.
 for d in (root/'src',root/'scripts',root,P/'reference_source'):sys.path.insert(0,str(d))
 # Child WATERec process also needs the same package paths.
 os.environ['PYTHONPATH']=os.pathsep.join(dict.fromkeys([str(root/'src'),str(root/'scripts'),str(root),str(P/'reference_source')]+[p for p in os.environ.get('PYTHONPATH','').split(os.pathsep) if p]))
 try:
  import numpy as np,torch,cv2,lmdb,yaml
  assert torch.cuda.is_available(),'CUDA unavailable'
  torch.set_num_threads(2);cv2.setNumThreads(1);torch.backends.cudnn.benchmark=False
  # Recover pinned SCOPE paths from the already prepared runtime, if caller did not pass them.
  import importlib.util
  for name,h in load(P/'runtime_lock.json')['scope_files'].items():
   spec=importlib.util.find_spec(Path(name).stem)
   if spec is None:
    found=sorted({p.parent for p in root.rglob(name) if p.is_file() and sha(p)==h})
    if not found:raise RuntimeError('Missing pinned SCOPE source: '+name)
    sys.path.insert(0,str(found[0]));os.environ['PYTHONPATH']=str(found[0])+os.pathsep+os.environ['PYTHONPATH']
  checked=preflight(root)
  import r15_joint as R
  from str_e2e.system import STRSystem
  from str_e2e.backends.efficient_global import GlobalEfficient
  from str_e2e.backends.efficient_global_r15 import GlobalEfficientR15
  from str_e2e.backends.efficient_cache import rgb_key
  from evaluate_unified_e2e_v1 import DATA,read_item
  manifest=load(P/'profile_manifest.json');ref=load(P/'historical_blind_reference.json');cal=load(P/'global_calibration.locked.json');r9=load(P/'r8_model_lock.json')['models']['matched_contrast']
  if a.smoke:manifest=[next(m for m in manifest if m['dataset']==ds and m['condition']=='original') for ds in ['iiit5k','ltb_clean_eval','u14m_artistic','blur_f030']]
  cfg=yaml.safe_load((root/'configs/system.local.yaml').read_text());cfg['device']='cuda:0'
  assets=cfg['assets'];assert sha(assets['official_checkpoint'])==load(P/'runtime_lock.json')['upstream_checkpoint_sha256'],'official checkpoint mismatch'
  asset_hashes={k:sha(v) for k,v in assets.items() if Path(v).is_file()}
  write(out/'run_lock.json',dict(mode='smoke' if a.smoke else 'profile64',gpu=torch.cuda.get_device_name(0),torch=torch.__version__,numpy=np.__version__,runtime_sources=checked,observed_asset_sha256=asset_hashes,manifest=manifest,profile_source_sha256=sha(P/'profiler.py'),runner_sha256=sha(__file__)))
  with contextlib.ExitStack() as stack:
   tx={ds:stack.enter_context(stack.enter_context(lmdb.open(str(DATA[ds][0]),readonly=True,lock=False,readahead=False)).begin()) for ds in sorted({s['dataset'] for s in manifest})}
   system=stack.enter_context(STRSystem(cfg));base=GlobalEfficient(system)
   baseline=object.__new__(GlobalEfficientR15);baseline.__dict__=base.__dict__.copy();baseline.r9_model=r9
   profiled=object.__new__(build_profiled(GlobalEfficientR15));profiled.__dict__=baseline.__dict__.copy()
   def image(m):
    im,_=read_item(tx[m['dataset']],m['index']);assert R.digest(im)==m['rgb_sha256']
    if m['condition']=='controlled_blur':im=R.controlled(im)
    assert R.digest(im)==m['actual_rgb_sha256'];return im
   def run_capture(model,im):
    old=model.predict_evidence;had='predict_evidence' in model.__dict__;capture={}
    def tapped(img):
     ev=old(img);capture.update({k:ev[k] for k in ['raw_candidates','full_table','spatial_table','table']});return ev
    model.predict_evidence=tapped
    try:res=R.e4(model,im,cal)
    finally:
     if had:model.predict_evidence=old
     else:del model.predict_evidence
    res['evidence']=capture;return res
   def run_profile(im):
    p=Profile(torch.cuda.synchronize);profiled._d1=p
    with p.observe_ar(profiled.w,rgb_key):res=run_capture(profiled,im)
    return res,dict(stages_ms=p.times,ar_events=p.events,vision_stats=profiled.vision_stats,ar_observation_hits=profiled.w.cache_hits,ar_observation_misses=profiled.w.cache_misses)
   warm=image(manifest[0]);run_capture(baseline,warm);run_profile(warm)
   print('R16D1_GPU_WARMUP_PASS',flush=True)
   with (out/'profile_blind.jsonl').open('x') as f:
    for i,m in enumerate(manifest):
     im=image(m)
     if i%2: prof,trace=run_profile(im);clean=run_capture(baseline,im)
     else: clean=run_capture(baseline,im);prof,trace=run_profile(im)
     p=parity(clean,prof);h=ref[m['key']];hist=dict(text_equal=R.norm(clean['text'])==h['text'],candidates_equal=[R.norm(s) for s in clean['candidates']]==h['candidates'])
     r=dict(key=m['key'],dataset=m['dataset'],condition=m['condition'],source_group=m['source_group'],clean=clean,profiled=prof,trace=trace,parity=p,historical_parity=hist)
     f.write(json.dumps(r,allow_nan=False)+'\n');f.flush()
     print('R16D1',i+1,len(manifest),m['key'],p['passed'],hist,flush=True)
     if not p['passed']:raise RuntimeError('Instrumented prediction/score parity failed; retain diagnostic')
  rows=[json.loads(l) for l in (out/'profile_blind.jsonl').read_text().splitlines()];assert len(rows)==len(manifest)
  result=[]
  for group in ['all']+sorted({r['dataset']+'/'+r['condition'] for r in rows}):
   rs=[r for r in rows if group=='all' or r['dataset']+'/'+r['condition']==group];events=[e for r in rs for e in r['trace']['ar_events'] if e['kind']=='score'];stage=collections.defaultdict(float)
   for r in rs:
    for k,v in r['trace']['stages_ms'].items():stage[k]+=v
   result.append(dict(group=group,n=len(rs),clean_mean_ms=float(np.mean([r['clean']['ms'] for r in rs])),clean_p95_ms=float(np.percentile([r['clean']['ms'] for r in rs],95)),profiled_mean_ms=float(np.mean([r['profiled']['ms'] for r in rs])),stage_mean_ms={k:v/len(rs) for k,v in stage.items()},ar_valid_raw_scores=sum(e['valid'] for e in events),ar_repeated_valid_raw_scores=sum(e['repeated_valid'] for e in events),ar_max_repeat_delta=max([e['max_repeat_delta'] for e in events],default=0),ar_unavailable_requests=sum(e['reason'] is not None for e in events),historical_text_parity=sum(r['historical_parity']['text_equal'] for r in rs),historical_candidate_parity=sum(r['historical_parity']['candidates_equal'] for r in rs)))
  write(out/'summary.json',result);status='PROFILE_COMPLETE' if all(all(r['historical_parity'].values()) for r in rows) else 'PROFILE_COMPLETE_HISTORICAL_DRIFT';write(out/'status.json',dict(status=status,n=len(rows),profile_blind_sha256=sha(out/'profile_blind.jsonl')));print(status,flush=True)
 except BaseException:
  write(out/'status.json',dict(status='PARTIAL_OR_FAILED',traceback=traceback.format_exc()));raise
 finally:
  dest=out.with_suffix('.zip');assert not dest.exists();
  with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED) as z:
   for f in sorted(out.rglob('*')):
    if f.is_file():z.write(f,f.relative_to(out))
  print('RESULT ZIP',dest,flush=True)
if __name__=='__main__':main()
