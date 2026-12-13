"""Run in the existing, fully prepared R16B E2E_final runtime (not raw repo)."""
import argparse,contextlib,hashlib,json,os,sys,time,csv,collections,traceback,zipfile
from pathlib import Path
from profiler import parity
from reuse_ar import reuse
from adaptive_d3 import build_class, fit_gate, norm, distance, expand, FEATURE_NAMES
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
  write(out/'run_lock.json',dict(gpu=torch.cuda.get_device_name(0),torch=torch.__version__,numpy=np.__version__,runtime_sources=checked,observed_asset_sha256={k:sha(v) for k,v in assets.items() if Path(v).is_file()},manifest_sha256=sha(P/'d3_manifest.json'),reference_sha256=sha(P/'d3_reference.json'),label_sha256=sha(P/'d3_labels.jsonl'),runner_sha256=sha(__file__),gate_source_sha256=sha(P/'adaptive_d3.py'),derived_sha256=sha(out/'derived_backend.py'),protocol='R16 train grouped OOF structural imitation; frozen R16 val intervention; no R16B evaluation'))
  with contextlib.ExitStack() as stack:
   tx={ds:stack.enter_context(stack.enter_context(lmdb.open(str(DATA[ds][0]),readonly=True,lock=False,readahead=False)).begin()) for ds in sorted({s['dataset'] for s in manifest})}
   system=stack.enter_context(STRSystem(cfg));base=GlobalEfficient(system)
   baseline=object.__new__(GlobalEfficientR15);baseline.__dict__=base.__dict__.copy();baseline.r9_model=r9
   adaptive=object.__new__(Adaptive);adaptive.__dict__=baseline.__dict__.copy()
   def image(m):
    im,_=read_item(tx[m['dataset']],m['index']);assert R.digest(im)==m['rgb_sha256'],m['key']
    if m['condition']=='controlled_blur':im=R.controlled(im)
    assert R.digest(im)==m['actual_rgb_sha256'],m['key'];return im
   def run_mode(im,mode,policy=None):
    model=baseline if mode=='baseline' else adaptive
    if mode!='baseline':model.d3_mode=mode;model.d3_policy=policy or {};model.d3_records=[]
    old=model.predict_evidence;had='predict_evidence' in model.__dict__;capture={}
    def tapped(img):
     ev=old(img);capture.update({k:ev[k] for k in ['raw_candidates','full_table','spatial_table','table']});return ev
    model.predict_evidence=tapped
    try:
     with reuse(model.w,rgb_key,'both') as st:res=R.e4(model,im,cal)
    finally:
     if had:model.predict_evidence=old
     else:del model.predict_evidence
    res['evidence']=capture;res['reuse_stats']=dict(st)
    res['views']=model.d3_records if mode!='baseline' else []
    return res
   def hist(m,res):
    h=ref[m['key']];return dict(text_equal=R.norm(res['text'])==R.norm(h['text']),candidates_equal=[R.norm(s) for s in res['candidates']]==[R.norm(s) for s in h['candidates']])
   def journal(f,row):f.write(json.dumps(row,allow_nan=False)+'\n');f.flush()
   smoke=[next(m for m in train if m['dataset']==ds and m['condition']=='original') for ds in ['iiit5k','u14m_artistic','blur_f030']]+[next(m for m in train if m['key']=='ltb_clean_eval:850:original')]
   warm=image(smoke[0]);run_mode(warm,'baseline');run_mode(warm,'capture')
   with (out/'smoke.jsonl').open('x') as f:
    for m in smoke:
     im=image(m);a0=run_mode(im,'baseline');a1=run_mode(im,'capture');check=parity(a0,a1)
     safe=run_mode(im,'learned',{'always_expand':True});safe_check=parity(a0,safe)
     no=run_mode(im,'none');co=run_mode(im,'consensus')
     journal(f,dict(key=m['key'],baseline=a0,capture=a1,parity=check,fallback_parity=safe_check,no_beam=no,consensus=co,historical=hist(m,a0)))
     assert safe_check['passed'],('fallback parity failure',m['key'],safe_check)
     if m['key']=='ltb_clean_eval:850:original':assert len(a1['views'])>1 and len(no['views'])>1,'multi-view smoke not exercised'
     assert check['passed'],('derived full path parity failure',m['key'],check)
     print('D3_SMOKE',m['key'],check['passed'],flush=True)
   if a.smoke:
    write(out/'status.json',dict(status='D3_SMOKE_COMPLETE',n=len(smoke),smoke_sha256=sha(out/'smoke.jsonl')));return
   records=[];train_hist=[]
   with (out/'train_capture.jsonl').open('x') as f:
    for i,m in enumerate(train):
     res=run_mode(image(m),'capture');h=hist(m,res);train_hist.append(h)
     for rec in res['views']:records.append(dict(rec,source_group=m['source_group'],key=m['key']))
     journal(f,dict(key=m['key'],source_group=m['source_group'],dataset=m['dataset'],condition=m['condition'],historical=h,result=res))
     if (i+1)%10==0 or i+1==len(train):print('D3_TRAIN_CAPTURE',i+1,len(train),'multi_views',len(records),flush=True)
   policy=fit_gate(records);write(out/'frozen_policy.json',policy);policy_hash=sha(out/'frozen_policy.json');print('D3_GATE_FROZEN',policy_hash,{k:v for k,v in policy.items() if k in ('n','positive','groups','oof_skip','threshold','always_expand','reason')},flush=True)
   write(out/'train_summary.json',dict(n_images=len(train),n_views=len(records),local_changed=sum(r['local_changed'] for r in records),variant_changed=sum(r['variant_changed'] for r in records),structural_positive=sum(r['needed'] for r in records),oracle_safe_skip=sum(not r['needed'] for r in records),historical_text_equal=sum(h['text_equal'] for h in train_hist),historical_candidates_equal=sum(h['candidates_equal'] for h in train_hist)))
   # Evaluation is on the untouched R16 validation split; no training/tuning on these rows.
   modes=['baseline','none','consensus','learned'];warm=image(smoke[-1]);[run_mode(warm,mode,policy) for mode in modes]
   with (out/'val_blind.jsonl').open('x') as f:
    for i,m in enumerate(val):
     im=image(m);res={};order=modes[i%4:]+modes[:i%4]
     for mode in order:res[mode]=run_mode(im,mode,policy)
     for mode in modes:assert R.norm(res[mode]['text']) in {R.norm(t) for t in res[mode]['candidates']}
     journal(f,dict(key=m['key'],dataset=m['dataset'],condition=m['condition'],source_group=m['source_group'],order=order,historical=hist(m,res['baseline']),results=res))
     if (i+1)%5==0 or i+1==len(val):print('D3_VAL',i+1,len(val),flush=True)
  assert sha(out/'frozen_policy.json')==policy_hash
  seal={n:sha(out/n) for n in ('smoke.jsonl','train_capture.jsonl','frozen_policy.json','train_summary.json','val_blind.jsonl','run_lock.json','derived_backend.py')};write(out/'prediction_seal.json',seal)
  # Only now attach GT from the sealed R16 labels archive, never used in the gate.
  labels={r['key']:R.norm(r['gt']) for r in map(json.loads,(P/'d3_labels.jsonl').read_text().splitlines())};assert len(labels)==528
  rows=[json.loads(l) for l in (out/'val_blind.jsonl').read_text().splitlines()];assert len(rows)==133
  def metrics(rs,mode):
   good=[r for r in rs if labels[r['key']]];err=[distance(R.norm(r['results'][mode]['text']),labels[r['key']]) for r in good];base=[distance(R.norm(r['results']['baseline']['text']),labels[r['key']]) for r in good];ms=np.array([r['results'][mode]['ms'] for r in rs]);bm=np.array([r['results']['baseline']['ms'] for r in rs]);views=[v for r in rs for v in r['results'][mode]['views']];den=sum(len(labels[r['key']]) for r in good)
   return dict(n=len(good),n_timed=len(rs),correct=sum(e==0 for e in err),accuracy=100*sum(e==0 for e in err)/len(good) if good else None,cer=100*sum(err)/den if den else None,coverage=sum(labels[r['key']] in {R.norm(t) for t in r['results'][mode]['candidates']} for r in good)/len(good)*100 if good else None,rescue=sum(a>0 and b==0 for a,b in zip(base,err)),regression=sum(a==0 and b>0 for a,b in zip(base,err)),mean_ms=float(ms.mean()),p95_ms=float(np.percentile(ms,95)),speedup=float(bm.mean()/ms.mean()),multi_views=len(views),beam_skips=sum(not v['expanded'] for v in views),same_transcript=sum(r['results'][mode]['text']==r['results']['baseline']['text'] for r in rs),same_candidate_set=sum(set(r['results'][mode]['candidates'])==set(r['results']['baseline']['candidates']) for r in rs))
  groups={'all':rows}
  for r in rows:groups.setdefault(r['dataset']+'/'+r['condition'],[]).append(r)
  report=[dict(group=g,mode=m,**metrics(rs,m)) for g,rs in groups.items() for m in modes];write(out/'metrics.json',report)
  # Paired source-group bootstrap: all repeated variants travel together.
  gr={}
  for r in rows:gr.setdefault(r['source_group'],[]).append(r)
  keys=sorted(gr);rng=np.random.default_rng(406163);draw=rng.integers(0,len(keys),size=(5000,len(keys)));ci=[]
  for mode in modes[1:]:
   mat=[]
   for k in keys:
    rr=gr[k];valid=[r for r in rr if labels[r['key']]];d=[int(R.norm(r['results'][mode]['text'])==labels[r['key']])-int(R.norm(r['results']['baseline']['text'])==labels[r['key']]) for r in valid]
    ed=[distance(R.norm(r['results'][mode]['text']),labels[r['key']])-distance(R.norm(r['results']['baseline']['text']),labels[r['key']]) for r in valid]
    mat.append([sum(d),len(valid),sum(ed),sum(len(labels[r['key']]) for r in valid),sum(r['results'][mode]['ms'] for r in rr),sum(r['results']['baseline']['ms'] for r in rr)])
   mat=np.asarray(mat);a1=mat[draw].sum(1);a0=mat.sum(0)
   for name,num,den,transform in [('delta_accuracy_pp',0,1,lambda v:v*100),('delta_cer_pp',2,3,lambda v:v*100),('latency_reduction_pct',4,5,lambda v:(1-v)*100)]:
    samples=transform(a1[:,num]/a1[:,den]);ci.append(dict(mode=mode,metric=name,value=float(transform(a0[num]/a0[den])),ci95=[float(x) for x in np.percentile(samples,[2.5,97.5])],groups=len(keys)))
  write(out/'paired_ci.json',ci);write(out/'status.json',dict(status='D3_COMPLETE',n_train=len(train),n_val=len(val),historical_val_text_equal=sum(r['historical']['text_equal'] for r in rows),historical_val_candidates_equal=sum(r['historical']['candidates_equal'] for r in rows),prediction_seal_sha256=sha(out/'prediction_seal.json')));print('D3_COMPLETE',flush=True)
 except BaseException:
  write(out/'status.json',dict(status='PARTIAL_OR_FAILED',traceback=traceback.format_exc()));raise
 finally:
  dest=out.with_suffix('.zip');assert not dest.exists()
  with zipfile.ZipFile(dest,'x',zipfile.ZIP_DEFLATED) as z:
   for f in sorted(out.rglob('*')):
    if f.is_file():z.write(f,f.relative_to(out))
  print('RESULT ZIP',dest,flush=True)
if __name__=='__main__':main()
