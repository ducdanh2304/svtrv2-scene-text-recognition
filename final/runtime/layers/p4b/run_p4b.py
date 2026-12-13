"""P4B frozen SCERV on official TextOCR validation. No fit or policy selection."""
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
import textocr_input as T
SEED=T.SEED
CAP=T.CAP

def rank(k):return hashlib.sha256((SEED+k).encode()).digest()
def sha(p):return R18.sha(p)
def load(p):return json.loads(Path(p).read_text())
def dump(p,x):R18.dump(p,x)
def metrics(rows):
 out={};arms=list(rows[0]['pred']);rng=np.random.default_rng(20261204)
 for subset in ('all_exact_clean','near_clean'):
  for kind in ('all','textocr_short','textocr_longer'):
   rr=[r for r in rows if (subset=='all_exact_clean' or not r['near_hits']) and (kind=='all' or r['stratum']==kind)]
   if not rr:continue
   gt=[norm(r['gt']) for r in rr];n=len(rr);lens=np.array(list(map(len,gt)));assert lens.min()>0
   err={a:np.array([distance(norm(r['pred'][a]),g) for r,g in zip(rr,gt)]) for a in arms};base=err['baseline'];ids=rng.integers(0,n,size=(10000,n));den=lens[ids].sum(1);ans={}
   for a,e in err.items():
    de=(e==0).astype(int)-(base==0).astype(int);dc=e-base;bad=dc[dc>0]
    ans[a]=dict(n=n,correct=int((e==0).sum()),accuracy=100*float((e==0).mean()),cer=100*float(e.sum()/lens.sum()),macro_ned=100*float((e/lens).mean()),errors=int(e.sum()),rescue=int((de==1).sum()),regression=int((de==-1).sum()),char_improved=int((dc<0).sum()),char_damaged=int((dc>0).sum()),worst_char_damage=int(max(0,dc.max())),delta_accuracy_ci=np.percentile(100*de[ids].mean(1),[2.5,97.5]).tolist(),delta_cer_ci=np.percentile(100*dc[ids].sum(1)/den,[2.5,97.5]).tolist())
   for a in ('uniform','exact','dual'):
    e=err['strict_guard'];b=err[a];d=(e==0).astype(int)-(b==0).astype(int);dc=e-b;ans['strict_vs_'+a]=dict(delta_acc=100*float(d.mean()),delta_cer=100*float(dc.sum()/lens.sum()),acc_ci=np.percentile(100*d[ids].mean(1),[2.5,97.5]).tolist(),cer_ci=np.percentile(100*dc[ids].sum(1)/den,[2.5,97.5]).tolist())
   ans['oracle']=dict(correct=sum(g in r['candidates'] for r,g in zip(rr,gt)),errors=sum(min(distance(g,c) for c in r['candidates']) for r,g in zip(rr,gt)),selection_failure=int(sum(bool(e>0) and g in r['candidates'] for e,r,g in zip(base,rr,gt))),generation_failure=sum(g not in r['candidates'] for r,g in zip(rr,gt)))
   ans['timing']=dict(mean_base_ms=float(np.mean([r['base_ms'] for r in rr])),mean_capture_verify_ms=float(np.mean([r['capture_verify_ms'] for r in rr])),p95_capture_verify_ms=float(np.percentile([r['capture_verify_ms'] for r in rr],95)),note='capture_verify includes R9 score extraction and NPZ writing; not optimized deployment latency')
   out[subset+':'+kind]=ans
 return out

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--cache',type=Path,required=True);a=ap.parse_args();root=a.root.resolve();out=a.out.resolve();out.mkdir(parents=True,exist_ok=False);os.chdir(root)
 for d in (root/'src',root/'scripts',root,P/'reference_source'):sys.path.insert(0,str(d))
 os.environ['PYTHONPATH']=os.pathsep.join([str(root/'src'),str(root/'scripts'),str(root),str(P/'reference_source'),os.environ.get('PYTHONPATH','')])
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
  checked=preflight(root);assert torch.cuda.is_available();torch.set_num_threads(2);cv2.setNumThreads(1);torch.backends.cudnn.benchmark=False
  cfg=yaml.safe_load((root/'configs/system.local.yaml').read_text());cfg['device']='cuda:0';old=load(P/'r18_run_lock.json');assets={k:sha(v) for k,v in cfg['assets'].items() if Path(v).is_file()};_,audit=R19.verify_relocated_assets(cfg['assets'],assets,old['assets'],root);dump(out/'asset_relocation_audit.json',audit)
  assert sha(P/'global_calibration.locked.json')==old['cal_sha256'] and sha(P/'r8_model_lock.json')==old['r9_sha256']
  cal=load(P/'global_calibration.locked.json');model=load(P/'r8_model_lock.json')['models']['matched_contrast'];policy=load(P/'candidate_policy.json');assert sha(P/'candidate_policy.json')=='80444b70e673e49d6e81394284b00af0bfc4d72e62b7ddc117b3d719b00e0aac'
  prior=load(P/'p4b_exposure.json');assert sha(P/'p4b_exposure.json')=='c3c7584361ec0fe09195b6c25c8385120a1537ecc38702695605cc246d885f15'
  a.cache.mkdir(parents=True,exist_ok=True);gt=R18.download(T.GT_URL,a.cache/'TextOCR_0.1_val.json');archive=R18.download(T.IMG_URL,a.cache/'train_val_images.zip')
  selected,elig=T.choose(load(gt),prior);assert len(selected)>0;rows=T.crops(selected,archive)
  # Reconstruct previous real crops from the original hash-locked archive to include near-duplicate sensitivity.
  hcache=a.cache.parent/'hiertext_download';hcache.mkdir(parents=True,exist_ok=True);harchive=R18.download(R18.IMG_URL,hcache/'test.tgz');assert sha(harchive)==old['external']['image_archive_sha256']
  oldnear,oldsource,oldrgb=T.prior_near(prior,harchive);exact,near=R18.historical(root);exact.update({h:'prior exposure' for h in prior['hashes']});near+=oldnear
  audited=T.audit(rows,exact,near,oldsource,oldrgb);manifest=[dict(x,near_hits=x['history_near_hits']) for x,_ in audited];clean=[(x,im) for x,im in audited if not x['exclude_exact_group']];assert clean
  dump(out/'dataset_provenance.json',dict(dataset='TextOCR 0.1',split='validation',gt_url=T.GT_URL,image_url=T.IMG_URL,gt_sha256=sha(gt),archive_sha256=sha(archive),hiertext_archive_sha256=sha(harchive),eligibility=elig,prior_real_crops=len(oldnear),historical_crops=9289,excluded_exact=sum(x['exclude_exact_group'] for x in manifest),near_flagged=sum(bool(x['history_near_hits']) for x in manifest),note='Source group ID, original bytes, decoded full-image RGB vs exposed real sources; crop exact vs all known exposures; dHash near vs historical and exposed real. No proof of upstream training independence.'))
  with (out/'manifest.jsonl').open('x') as f:
   for r in manifest:R18.emit(f,r)
  # Freeze cohort and label-independent inference inputs before constructing system.
  dump(out/'run_lock.json',dict(protocol='P4B TextOCR official validation, one word-level instance per source, disjoint from known prior exposures; no fit or tuning; length strata 3-8 vs 9-100 normalized characters; near sensitivity against historical and exposed real only',seed=SEED,cap_per_stratum=CAP,eligible=elig,counts={k:sum(x['stratum']==k for x,_ in clean) for k in ('textocr_short','textocr_longer')},manifest_sha256=sha(out/'manifest.jsonl'),policy_sha256=sha(P/'candidate_policy.json'),prior_sha256=sha(P/'p4b_exposure.json'),input_sha256=sha(P/'textocr_input.py'),provenance_sha256=sha(out/'dataset_provenance.json'),sources={k:sha(v) for k,v in checked.items()},runner_sha256=sha(__file__),infer_sha256=sha(P/'frozen_infer.py'),capture_sha256=sha(P/'capture_details.py'),evidence_sha256=sha(P/'evidence_r9.py'),cal_sha256=sha(P/'global_calibration.locked.json'),r9_sha256=sha(P/'r8_model_lock.json'),gt_sha256=sha(gt),archive_sha256=sha(archive),gpu=torch.cuda.get_device_name(0)))
  Adaptive,derived=build_class(GlobalEfficientR15);(out/'derived_backend.py').write_text(derived);state={}
  def tapped(scope,rec,im,mdl):
   with R.tap_cross() as cap:result,geometry=capture_scope(scope,rec,im)
   rr=R.r9_select(result,cap,mdl);state.update(cap=cap,rec=rr);return result,geometry,rr
  glob=Adaptive._batch_evidence.__globals__;assert 'capture_r9' in glob;glob['capture_r9']=tapped
  (out/'logq').mkdir();preds=[]
  with STRSystem(cfg) as system,(out/'blind.jsonl').open('x') as f,(out/'r9_capture.jsonl').open('x') as g:
   base=GlobalEfficient(system);m=object.__new__(Adaptive);m.__dict__=base.__dict__.copy();m.r9_model=model
   for i,(r,im) in enumerate(clean):
    state.clear();start=time.perf_counter()
    with reuse(m.w,rgb_key,'both'):b=R.e4(m,im,cal)
    elapsed=(time.perf_counter()-start)*1000;assert state and state['rec']==b['r9'];rr=state['rec'];raw=dict(key=r['key'],source_group=r['group'],stratum=r['stratum'],baseline=b,trace=m.d5_trace,image_features=image_features(im));tables(raw,cal)
    start=time.perf_counter();ext=capture_details(state['cap'],rr,b['candidates'],R7,R8,R6,model,out,i);cap=dict(key=r['key'],candidates=b['candidates'],baseline=b['text'],r9=rr,**ext);p,x=infer(raw,cap,cal,policy);p.update(native=norm(b['pred']['b0']),s2=norm(b['pred']['motion']),art=norm(b['pred']['fuse']),scope_r9=norm(rr['r9']));t=(time.perf_counter()-start)*1000
    row=dict(key=r['key'],source_group=r['group'],stratum=r['stratum'],pred=p,candidates=b['candidates'],base_ms=elapsed,capture_verify_ms=t,raw=raw);R18.emit(f,row);R18.emit(g,cap);preds.append({k:v for k,v in row.items() if k!='raw'})
    if (i+1)%10==0 or i+1==len(clean):print('P4B',i+1,len(clean),flush=True)
  # Seal blind predictions before joining labels.
  dump(out/'blind_seal.json',{str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file()});labels={x['key']:x for x,_ in clean};assert len(preds)==len(labels)
  scored=[dict(r,gt=labels[r['key']]['gt'],near_hits=labels[r['key']]['history_near_hits']) for r in preds];dump(out/'evaluation.json',metrics(scored))
  with (out/'scored.jsonl').open('x') as f:
   for r in scored:R18.emit(f,r)
  dump(out/'status.json',dict(status='P4B_COMPLETE',n=len(scored),counts={k:sum(r['stratum']==k for r in scored) for k in ('textocr_short','textocr_longer')},blind_seal_sha256=sha(out/'blind_seal.json'),evaluation_sha256=sha(out/'evaluation.json'),scored_sha256=sha(out/'scored.jsonl')))
 except BaseException:
  dump(out/'status.json',dict(status='PARTIAL_OR_FAILED',traceback=traceback.format_exc()));raise
 finally:
  with zipfile.ZipFile(out.with_suffix('.zip'),'x',zipfile.ZIP_DEFLATED) as z:
   for f in sorted(out.rglob('*')):
    if f.is_file():z.write(f,f.relative_to(out))
if __name__=='__main__':main()
