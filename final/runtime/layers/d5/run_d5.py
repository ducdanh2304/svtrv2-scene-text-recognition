"""Run in the existing, fully prepared R16B E2E_final runtime (not raw repo)."""
import argparse,contextlib,hashlib,json,os,sys,time,csv,collections,traceback,zipfile
from pathlib import Path
from profiler import parity
from reuse_ar import reuse
from verify_d5 import build_class
from analyze_d5 import main as analyze
from rapidfuzz.distance.Levenshtein import distance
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
  manifest=load(P/'d3_manifest.json');ref=load(P/'d3_reference.json');cal=load(P/'global_calibration.locked.json');r9=load(P/'r8_model_lock.json')['models']['matched_contrast']
  train=[m for m in manifest if m['split']=='train'];val=[m for m in manifest if m['split']=='val'];assert len(train)==395 and len(val)==133
  assert not ({m['source_group'] for m in train}&{m['source_group'] for m in val})
  assert not ({m['actual_rgb_sha256'] for m in train}&{m['actual_rgb_sha256'] for m in val})
  assert len({m['key'] for m in manifest})==528
  cfg=yaml.safe_load((root/'configs/system.local.yaml').read_text());cfg['device']='cuda:0'
  assets=cfg['assets'];assert sha(assets['official_checkpoint'])==load(P/'runtime_lock.json')['upstream_checkpoint_sha256'],'official checkpoint mismatch'
  Adaptive,derived=build_class(GlobalEfficientR15);(out/'derived_backend.py').write_text(derived)
  write(out/'run_lock.json',dict(gpu=torch.cuda.get_device_name(0),torch=torch.__version__,numpy=np.__version__,runtime_sources=checked,observed_asset_sha256={k:sha(v) for k,v in assets.items() if Path(v).is_file()},manifest_sha256=sha(P/'d3_manifest.json'),reference_sha256=sha(P/'d3_reference.json'),label_sha256=sha(P/'d3_labels.jsonl'),runner_sha256=sha(__file__),capture_source_sha256=sha(P/'verify_d5.py'),analysis_source_sha256=sha(P/'analyze_d5.py'),derived_sha256=sha(out/'derived_backend.py'),protocol='R16 D5 frozen candidate raw evidence capture; train-only pair fit; validation diagnostic; no R16B evaluation'))
  with contextlib.ExitStack() as stack:
   tx={ds:stack.enter_context(stack.enter_context(lmdb.open(str(DATA[ds][0]),readonly=True,lock=False,readahead=False)).begin()) for ds in sorted({s['dataset'] for s in manifest})}
   system=stack.enter_context(STRSystem(cfg));base=GlobalEfficient(system)
   baseline=object.__new__(GlobalEfficientR15);baseline.__dict__=base.__dict__.copy();baseline.r9_model=r9
   adaptive=object.__new__(Adaptive);adaptive.__dict__=baseline.__dict__.copy()
   def image(m):
    im,_=read_item(tx[m['dataset']],m['index']);assert R.digest(im)==m['rgb_sha256'],m['key']
    if m['condition']=='controlled_blur':im=R.controlled(im)
    assert R.digest(im)==m['actual_rgb_sha256'],m['key'];return im
   def run_mode(im):
    with reuse(adaptive.w,rgb_key,'both') as st:res=R.e4(adaptive,im,cal)
    return res,adaptive.d5_trace
   def journal(f,row):f.write(json.dumps(row,allow_nan=False)+'\n');f.flush()
   smoke=[next(m for m in train if m['dataset']==ds and m['condition']=='original') for ds in ['iiit5k','u14m_artistic','blur_f030']]+[next(m for m in train if m['key']=='ltb_clean_eval:850:original')]
   run_mode(image(smoke[0]))
   from verify_d5 import pool
   def capture(m):
    res,tr=run_mode(image(m));h=ref[m['key']]
    assert R.norm(res['text'])==R.norm(h['text']) and [R.norm(s) for s in res['candidates']]==[R.norm(s) for s in h['candidates']],('historical mismatch',m['key'])
    assert tr['candidates']==res['candidates']
    p=pool(tr,cal,list(range(len(tr['candidates']))));assert p is not None and np.allclose(p,res['posterior'],rtol=1e-6,atol=1e-8),('raw replay mismatch',m['key'])
    return dict(key=m['key'],dataset=m['dataset'],condition=m['condition'],source_group=m['source_group'],split=m['split'],baseline=res,trace=tr)
   with (out/'smoke.jsonl').open('x') as f:
    for m in smoke:journal(f,capture(m));print('D5_SMOKE',m['key'],flush=True)
   if a.smoke:
    write(out/'status.json',dict(status='D5_SMOKE_COMPLETE',n=4));return
   for split,cohort in [('train',train),('val',val)]:
    with (out/(split+'_blind.jsonl')).open('x') as f:
     for i,m in enumerate(cohort):
      journal(f,capture(m))
      if (i+1)%10==0 or i+1==len(cohort):print('D5_'+split.upper(),i+1,len(cohort),flush=True)
  seal={n:sha(out/n) for n in ('smoke.jsonl','train_blind.jsonl','val_blind.jsonl','run_lock.json','derived_backend.py')};write(out/'capture_seal.json',seal)
  analyze(out,P/'d3_labels.jsonl',cal)
  write(out/'status.json',dict(status='D5_COMPLETE',n_train=len(train),n_val=len(val),capture_seal_sha256=sha(out/'capture_seal.json')));print('D5_COMPLETE',flush=True)
 except BaseException:
  write(out/'status.json',dict(status='PARTIAL_OR_FAILED',traceback=traceback.format_exc()));raise
 finally:
  dest=out.with_suffix('.zip');assert not dest.exists()
  with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED) as z:
   for f in sorted(out.rglob('*')):
    if f.is_file():z.write(f,f.relative_to(out))
  print('RESULT ZIP',dest,flush=True)
if __name__=='__main__':main()
