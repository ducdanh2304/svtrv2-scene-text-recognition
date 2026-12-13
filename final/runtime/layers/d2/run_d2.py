"""Run in the existing, fully prepared R16B E2E_final runtime (not raw repo)."""
import argparse,contextlib,hashlib,json,os,sys,time,csv,collections,traceback,zipfile
from pathlib import Path
from profiler import parity
from reuse_ar import reuse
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
  write(out/'run_lock.json',dict(mode='smoke' if a.smoke else 'profile64',gpu=torch.cuda.get_device_name(0),torch=torch.__version__,numpy=np.__version__,runtime_sources=checked,observed_asset_sha256=asset_hashes,manifest=manifest,profile_source_sha256=sha(P/'profiler.py'),reuse_source_sha256=sha(P/'reuse_ar.py'),runner_sha256=sha(__file__)))
  with contextlib.ExitStack() as stack:
   tx={ds:stack.enter_context(stack.enter_context(lmdb.open(str(DATA[ds][0]),readonly=True,lock=False,readahead=False)).begin()) for ds in sorted({s['dataset'] for s in manifest})}
   system=stack.enter_context(STRSystem(cfg));base=GlobalEfficient(system)
   baseline=object.__new__(GlobalEfficientR15);baseline.__dict__=base.__dict__.copy();baseline.r9_model=r9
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
   modes=['baseline','predict','scores','both']
   def run_mode(im,mode):
    # Baseline is untouched; optimized arms alone pay wrapper/hash overhead.
    if mode=='baseline':return run_capture(baseline,im),{}
    with reuse(baseline.w,rgb_key,mode) as st:res=run_capture(baseline,im)
    return res,dict(st)
   warm=image(manifest[0]);
   for mode in modes:run_mode(warm,mode)
   with (out/'profile_blind.jsonl').open('x') as f:
    for i,m in enumerate(manifest):
     im=image(m);results={};stats={};order=modes[i%4:]+modes[:i%4]
     for mode in order:results[mode],stats[mode]=run_mode(im,mode)
     clean=results['baseline'];h=ref[m['key']]
     hist=dict(text_equal=R.norm(clean['text'])==h['text'],candidates_equal=[R.norm(s) for s in clean['candidates']]==h['candidates'])
     checks={mode:parity(clean,results[mode]) for mode in modes[1:]}
     row=dict(key=m['key'],dataset=m['dataset'],condition=m['condition'],source_group=m['source_group'],order=order,results=results,stats=stats,parity=checks,historical_parity=hist)
     f.write(json.dumps(row,allow_nan=False)+'\n');f.flush()
     print('R16D2',i+1,len(manifest),m['key'],{k:v['passed'] for k,v in checks.items()},hist,flush=True)
     if not all(p['passed'] for p in checks.values()) or not all(hist.values()):raise RuntimeError('Parity failure: inspect partial ZIP before further evaluation')
  rows=[json.loads(l) for l in (out/'profile_blind.jsonl').read_text().splitlines()];assert len(rows)==len(manifest)
  report=[]
  for group in ['all']+sorted({r['dataset']+'/'+r['condition'] for r in rows}):
   rs=[r for r in rows if group=='all' or r['dataset']+'/'+r['condition']==group];base=np.array([r['results']['baseline']['ms'] for r in rs])
   for mode in modes:
    v=np.array([r['results'][mode]['ms'] for r in rs]);counts=collections.Counter()
    for r in rs:counts.update(r['stats'][mode])
    report.append(dict(group=group,mode=mode,n=len(rs),mean_ms=float(v.mean()),p95_ms=float(np.percentile(v,95)),mean_paired_delta_ms=float((v-base).mean()),speedup=float(base.mean()/v.mean()),counts=dict(counts),max_posterior_delta=max((r['parity'][mode]['max_posterior_delta'] for r in rs),default=0.) if mode!='baseline' else 0.))
  write(out/'summary.json',report);write(out/'status.json',dict(status='REUSE_COMPLETE',n=len(rows),profile_blind_sha256=sha(out/'profile_blind.jsonl')));print('REUSE_COMPLETE',flush=True)
 except BaseException:
  write(out/'status.json',dict(status='PARTIAL_OR_FAILED',traceback=traceback.format_exc()));raise
 finally:
  dest=out.with_suffix('.zip');assert not dest.exists();
  with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED) as z:
   for f in sorted(out.rglob('*')):
    if f.is_file():z.write(f,f.relative_to(out))
  print('RESULT ZIP',dest,flush=True)
if __name__=='__main__':main()
