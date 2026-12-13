"""P2B frozen teacher capture; no labels or fitting in this process."""
import argparse, gzip, hashlib, io, json, os, re, sys, tarfile, time, traceback, zipfile
from pathlib import Path
import numpy as np
from PIL import Image
from rapidfuzz.distance.Levenshtein import distance
import run_r18 as R18
from frozen_infer import infer
from capture_details import capture_details
from reliability import tables, norm, image_features
P=Path(__file__).resolve().parent
from p2b_data import load_blind, fsha, ZIP_SHA, MANIFEST_SHA
from profile_latency import Profile, profile_subset, smi_snapshot
from spatial_native import install_spatial
from fit_spatial import fit_sealed
from ablation_backend import install as install_ablation
from ablation_infer import infer as infer_missing
from adapter_integration import build_adapter,verify_paths

def sha(p):return R18.sha(p)
def load(p):return json.loads(Path(p).read_text())
def dump(p,x):R18.dump(p,x)
def main():
 ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--data',type=Path,required=True);ap.add_argument('--p2a',type=Path,required=True);a=ap.parse_args();root=a.root.resolve();out=a.out.resolve();out.mkdir(parents=True,exist_ok=False);os.chdir(root)
 for d in (root/'src',root/'scripts',root,P/'reference_source'):sys.path.insert(0,str(d))
 os.environ['PYTHONPATH']=os.pathsep.join([str(root/'src'),str(root/'scripts'),str(root),str(P/'reference_source'),str(P),os.environ.get('PYTHONPATH','')])
 try:
  import torch,cv2,yaml
  import r15_joint as R, r7_core as R7, r6_core as R6, r8 as R8, run_r19 as R19
  from run_d5 import preflight
  from verify_d5 import build_class
  from reuse_ar import reuse
  from str_e2e.system import STRSystem
  from str_e2e.backends.joint import capture_scope
  from str_e2e.backends.efficient_global import GlobalEfficient
  from str_e2e.backends.efficient_global_r15 import GlobalEfficientR15
  from str_e2e.backends.efficient_cache import rgb_key
  checked=preflight(root);assert {k:sha(v) for k,v in checked.items()}==load(P/'previous_runtime_lock.json')['sources'];assert torch.cuda.is_available();torch.set_num_threads(2);cv2.setNumThreads(1);torch.backends.cudnn.benchmark=False
  cfg=yaml.safe_load((root/'configs/system.local.yaml').read_text());cfg['device']='cuda:0';old=load(P/'r18_run_lock.json');assets={k:sha(v) for k,v in cfg['assets'].items() if Path(v).is_file()};_,audit=R19.verify_relocated_assets(cfg['assets'],assets,old['assets'],root);dump(out/'asset_relocation_audit.json',audit)
  assert sha(P/'global_calibration.locked.json')==old['cal_sha256'] and sha(P/'r8_model_lock.json')==old['r9_sha256']
  cal=load(P/'global_calibration.locked.json');model=load(P/'r8_model_lock.json')['models']['matched_contrast'];policy=load(P/'candidate_policy.json');assert sha(P/'candidate_policy.json')=='80444b70e673e49d6e81394284b00af0bfc4d72e62b7ddc117b3d719b00e0aac'
  data_lock=load(a.data/'data_lock.json');assert sha(a.data/'data_lock.json')==sha(P/'v2_data_lock.json');assert data_lock['files']['blind_manifest.jsonl']==sha(a.data/'blind_manifest.jsonl')
  dump(out/'run_lock.json',dict(protocol='A123 replacement of motion recognizer; exact latest frozen pipeline and V2 cohort',data_lock=data_lock,policy_sha256=sha(P/'candidate_policy.json'),sources={k:sha(v) for k,v in checked.items()},runner_sha256=sha(__file__),adapter_integration_sha256=sha(P/'adapter_integration.py'),final_policy_sha256=sha(P/'final_candidate_policy.json'),worker_patched_sha256=sha(P/'worker_patched.py'),timing_protocol='warm synchronized wall-clock; image loading, mode-selection RPC and metric scoring excluded; no-verifier nested; both motion models resident',ablation_backend_sha256=sha(P/'ablation_backend.py'),ablation_infer_sha256=sha(P/'ablation_infer.py'),fit_source_sha256=sha(P/'fit_spatial.py'),infer_sha256=sha(P/'frozen_infer.py'),capture_sha256=sha(P/'capture_details.py'),evidence_sha256=sha(P/'evidence_r9.py'),cal_sha256=sha(P/'global_calibration.locked.json'),r9_sha256=sha(P/'r8_model_lock.json'),gpu=torch.cuda.get_device_name(0)))
  Adaptive,derived=build_class(GlobalEfficientR15);(out/'derived_backend_original.py').write_text(derived);derived=install_spatial(Adaptive,derived);assert hashlib.sha256(derived.encode()).hexdigest()=='04e7c2ca78d85d131d6a4262c5518fe8c9fa7fb81141788a9eb2f76f5e1bcb72';(out/'derived_backend.py').write_text(derived);ab=install_ablation(Adaptive,derived);(out/'ablation_backend_runtime.py').write_text(ab);state={}
  def tapped(scope,rec,im,mdl):
   with R.tap_cross() as cap:result,geometry=capture_scope(scope,rec,im)
   rr=R.r9_select(result,cap,mdl);state.update(cap=cap,rec=rr);return result,geometry,rr
  glob=Adaptive._batch_evidence.__globals__;assert 'capture_r9' in glob;glob['capture_r9']=tapped
  # Verify and patch only the worker source, AFTER all original runtime source locks pass.
  worker=Path(checked['str_e2e.backends.waterec_ar_worker'])
  original=worker.read_bytes()
  assert original==(P/'worker_original.py').read_bytes(),'Unexpected worker bytes'
  modes=['final','s2_aug_final','symmetric_single','global_only','native']
  for name,h in {'full_refit_policy.json': '3a6048d4995c9d4897dcfeaf0bb7d48de59552a1e41b4119f62b2edd9ae67fc9', 'final_candidate_policy.json': '1edccf34ed8f1e3a66ffdb6e1a3886b61fbf67818854ee5f4b34bcd83ced02e1', 'pairwise_edit_policy.json': '40b1d2785048d3e609231f7194b17002b29b58880c3075cd64a2e35598208b3d'}.items():assert sha(P/name)==h,name
  policies={mode:load(P/'final_candidate_policy.json') for mode in modes if mode!='native'}
  edit_policy=load(P/'pairwise_edit_policy.json')
  records=[]
  worker.write_bytes((P/'worker_patched.py').read_bytes())
  # Avoid timestamp-based bytecode reuse after changing worker source.
  import importlib.util
  Path(importlib.util.cache_from_source(str(worker))).unlink(missing_ok=True)
  try:
   with STRSystem(cfg) as system:
    base=GlobalEfficient(system);m=object.__new__(Adaptive);m.__dict__=base.__dict__.copy();m.r9_model=model
    original_motion=(m.motion,m.s2net,m.s2rec)
    adapter_bundle,adapter_audit=build_adapter(system,m,root)
    dump(out/'adapter_audit.json',adapter_audit)
    def rpc(action,**kwargs):
     m.w.proc.stdin.write(json.dumps(dict(action=action,**kwargs))+'\n');m.w.proc.stdin.flush()
     response=m.w._next_json();assert response['status']=='ok',response
     return response
    def set_mode(mode):rpc('latency_mode',mode=mode)
    original_tta=m.r3.tta
    assert original_tta is True
    def execute(mode,r,im,capture=False):
     m.motion,m.s2net,m.s2rec=original_motion if mode in ('s2_aug_final','native') else adapter_bundle
     set_mode('baseline')
     m.spatial_mode='baseline' if mode=='symmetric_single' else 'native_spatial'
     m.ablate_global_only=mode=='global_only'
     m.r3.tta=False
     state.clear()
     if mode=='native':
      import longtext_final as LT
      torch.cuda.synchronize();start=time.perf_counter()
      with torch.inference_mode(): nz=m.scope.recognizer.base._forward_grouped([im],max_ratio=12)[0];nt=norm(LT.greedy_ctc(nz,m.chars))
      torch.cuda.synchronize();return dict(text=nt,ms=(time.perf_counter()-start)*1000)
     torch.cuda.synchronize();start=time.perf_counter()
     with torch.inference_mode():
      with reuse(m.w,rgb_key,'both') as stats:b=R.e4(m,im,cal)
      # E4 synchronizes CUDA before return. This is the nested time to MAP anchor.
      anchor_ms=(time.perf_counter()-start)*1000
      if mode=='global_only':
       assert not state and b['r9']['status']=='ablation_disabled'
       assert b['pred']['scope'] is None and b['pred']['scope_s2'] is None
       assert not b['spatial_used'] and m.d5_trace['raw_spatial']==[None]*4
       rr=b['r9'];cap_live={}
      else:
       assert state and state['rec']==b['r9'];rr=state['rec'];cap_live=state['cap']
      raw=dict(key=r['key'],source_group=r['group'],stratum=r['bucket']+':'+r['view'],baseline=b,trace=m.d5_trace,image_features=image_features(im));tables(raw,cal)
      ext=capture_details(cap_live,rr,b['candidates'],R7,R8,R6,model,None,0)
      cap=dict(key=r['key'],candidates=b['candidates'],baseline=b['text'],r9=rr,**ext)
      pred,x=(infer_missing if mode=='global_only' else infer)(raw,cap,cal,policies[mode])
     torch.cuda.synchronize();ms=(time.perf_counter()-start)*1000
     x=np.ascontiguousarray(x,dtype=np.float64)
     v=dict(text=norm(pred['strict_guard']),candidates=b['candidates'],pred=pred,ms=ms,feature_hash=hashlib.sha256(x.tobytes()).hexdigest(),feature_shape=list(x.shape),rpc=dict(stats),spatial_audit=dict(m.spatial_audit),r3_tta=bool(m.r3.tta),anchor_ms=anchor_ms,motion_variant=m.motion.variant)
     v['nominations']={k:None if t is None else norm(t) for k,t in b['pred'].items()}|{'scope_r9':None if rr['r9'] is None else norm(rr['r9'])}
     anchor=pred['baseline'];cs=[y for y in b['candidates'] if y!=anchor];assert len(cs)==len(x)
     if mode=='final':
      xx=(x-np.asarray(policies['final']['mean']))/np.asarray(policies['final']['scale'])
      score=xx@np.asarray(edit_policy['coef'])+edit_policy['intercept']
      v['pairwise_edit']=cs[int(np.argmax(score))] if len(score) and score.max()>0 else anchor
      v['exact_only']=norm(pred['exact'])
      pool=b['candidates'];pp=np.asarray(b['posterior'],float)
      assert len(pool)==len(pp) and np.isclose(pp.sum(),1)
      v['mbr']=pool[int(np.argmin([sum(float(w)*distance(y,t) for t,w in zip(pool,pp)) for y in pool]))]
     return v
    # Actual test pixels and manifest, labels not opened until prediction seal.
    from p2b_data import rgb
    manifest=[json.loads(l) for l in (a.data/'blind_manifest.jsonl').read_text().splitlines()]
    assert len(manifest)==data_lock['n']==len({r['key'] for r in manifest})
    def load_one(r):
     path=(a.data/r['file']).resolve();assert path.is_relative_to(a.data.resolve())
     im=Image.open(path).convert('RGB');assert rgb(im)==r['rgb_sha256'] and list(im.size)==r['size'];return im
    warm={}
    for r in manifest:warm.setdefault((r['bucket'],r['view']),r)
    m.motion,m.s2net,m.s2rec=adapter_bundle
    adapter_audit['live_paths']=verify_paths(m,adapter_bundle,[load_one(r) for r in warm.values()])
    dump(out/'adapter_audit.json',adapter_audit)
    print('ADAPTER_RAW_AND_SPATIAL_HOOKS_PASS',flush=True)
    # Old-final parity on one observation per existing stratum, before the full run.
    # No ground truth is accessed here; this is a pre-existing reproducibility lock.
    early_ref=load(P/'v2_reference.json')['rows']
    early=[]
    for mode in modes:
     for r in warm.values():
      v=execute(mode,r,load_one(r))
      if mode=='s2_aug_final':
       ref=early_ref[r['key']]
       pool_sha=hashlib.sha256(json.dumps(v['candidates'],ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
       assert v['text']==ref['text'] and pool_sha[:24]==ref['pool_sha'] and v['feature_hash'][:24]==ref['feature_hash'], ('Early S2 final parity failed',r['key'])
       early.append(r['key'])
    dump(out/'early_v2_parity.json',dict(n=len(early),keys=early,passed=True))
    print('EARLY_V2_PARITY_PASS',len(early),flush=True)
    torch.cuda.reset_peak_memory_stats();rpc('profile_reset');rpc('profile_read')
    with (out/'paired.jsonl').open('x') as f:
     for i,r in enumerate(manifest):
      im=load_one(r);order=modes[i%len(modes):]+modes[:i%len(modes)]
      vals={mode:execute(mode,r,im) for mode in order}
      assert all(vals['native']['text']==vals[m]['nominations']['b0'] for m in ('final','s2_aug_final','symmetric_single','global_only')),r['key']
      assert all(vals[k]['motion_variant']=='a123' for k in ('final','symmetric_single','global_only')) and vals['s2_aug_final']['motion_variant']=='s2_aug'
      fv=vals['final']
      vals['no_verifier']=dict(text=norm(fv['pred']['baseline']),ms=fv['anchor_ms'],candidates=fv['candidates'],timing='nested_to_MAP_anchor')
      for k in ('exact_only','pairwise_edit','mbr'):
       vals[k]=dict(text=fv[k],candidates=fv['candidates'])
      row=dict(key=r['key'],group=r['group'],bucket=r['bucket'],view=r['view'],results=vals)
      R18.emit(f,row);records.append(row)
      if (i+1)%25==0:print('ABLATION_PAIRED',i+1,len(manifest),flush=True)
    # Separate per-process peak diagnostic; not simultaneous total device peak.
    dump(out/'memory.json',dict(parent_peak_allocated_bytes=int(torch.cuda.max_memory_allocated()),worker=rpc('profile_read'),smi_snapshot=smi_snapshot(),note='Separate allocator peaks; not a simultaneous total device peak.'))
  finally:
   worker.write_bytes(original);Path(importlib.util.cache_from_source(str(worker))).unlink(missing_ok=True)
  dump(out/'blind_seal.json',{'paired.jsonl':sha(out/'paired.jsonl')})
  assert sha(out/'paired.jsonl')==load(out/'blind_seal.json')['paired.jsonl']
  assert sha(a.data/'labels.jsonl')==data_lock['files']['labels.jsonl']
  labels={r['key']:r['gt'] for r in map(json.loads,(a.data/'labels.jsonl').read_text().splitlines())}
  assert set(labels)=={r['key'] for r in records}
  from ablation_score import evaluate
  reference=load(P/'v2_reference.json');expected=reference['rows'];observed={}
  assert set(expected)=={r['key'] for r in records}
  parity={'n':len(records),'text':0,'candidate_pool':0,'feature_hash':0}
  for row in records:
   v=row['results']['s2_aug_final'];ref=expected[row['key']]
   parity['text']+=v['text']==ref['text']
   pool_sha=hashlib.sha256(json.dumps(v['candidates'],ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
   observed[row['key']]=dict(pool_sha=pool_sha,feature_hash=v['feature_hash'])
   parity['candidate_pool']+=pool_sha[:24]==ref['pool_sha']
   parity['feature_hash']+=v['feature_hash'][:24]==ref['feature_hash']
  def aggregate(field):
   return hashlib.sha256(json.dumps([(k,observed[k][field]) for k in sorted(observed)],ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
  parity['full_pool_digest_match']=aggregate('pool_sha')==reference['full_pool_digest']
  parity['full_feature_digest_match']=aggregate('feature_hash')==reference['full_feature_digest']
  dump(out/'v2_parity.json',parity)
  assert parity['text']==parity['n'] and parity['full_pool_digest_match'] and parity['full_feature_digest_match'], ('Original S2 final parity failed; do not compare',parity)
  report=evaluate(records,labels)
  report.update(timing_protocol=dict(unit='ms per loaded RGB crop',gpu= torch.cuda.get_device_name(0),batch_observations=1,warmup_per_stratum=True,cuda_sync=True,order='cyclic per observation',both_motion_models_resident=True,excludes=['file I/O and RGB decode','mode-selection RPC','model loading','offline metric scoring'],no_verifier='nested time to MAP anchor, not an independently timed arm'),coverage_complete=data_lock['coverage_complete'],accepted_counts=data_lock['accepted_counts'],v2_parity=parity,
       scope='Adapter A123 replaces S2_AUG in the latest final and spatial ablations; old final rerun as s2_aug_final. All calibration, R9 and 118-feature verifier coefficients unchanged, no refit. Exposed V2 cohort, 710 observations, no independent test claim. Old-final parity is checked against V2. No-verifier timing nested to MAP anchor.')
  dump(out/'evaluation.json',report)
  dump(out/'status.json',dict(status='ADAPTER_ABLATION_COMPLETE',coverage_complete=data_lock['coverage_complete'],v2_prediction_parity=(parity['text']==parity['n']),v2_candidate_parity=parity['full_pool_digest_match'],scope=report['scope']))
  print(json.dumps(report,indent=2),flush=True)
 except BaseException:
  dump(out/'status.json',dict(status='PARTIAL_OR_FAILED',traceback=traceback.format_exc()));raise
if __name__=='__main__':main()
