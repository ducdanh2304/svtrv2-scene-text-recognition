"""One frozen capture per image; R18 replay diagnostic only, new group-disjoint calibration/test."""
import argparse, hashlib, json, os, sys, time, traceback, zipfile, inspect
from pathlib import Path
import numpy as np
import run_r18 as R18
from reliability import tables,prepare,image_features,select,predict,metrics,norm
P=Path(__file__).resolve().parent

def dump(p,x):R18.dump(p,x)
def load(p):return json.loads(Path(p).read_text())
def sha(p):return R18.sha(p)
def journal(f,x):R18.emit(f,x)
def read(p):return [json.loads(x) for x in Path(p).read_text().splitlines()]

def synth(seed,n,split):
 # Same text rendering family, independent strings. Train mixtures span two directions;
 # held-out blur uses a horizontal kernel not present in new calibration.
 R18.SEED=seed;R18.N_SYN=n
 src=inspect.getsource(R18.synthetic)
 old='k=9 if i%2 else 13; kernel=np.eye(k,dtype=np.float32)/k;'
 assert src.count(old)==1
 if split=='cal':new='k=(5,9,13,17)[i%4]; kernel=(np.eye(k,dtype=np.float32) if i%2 else np.fliplr(np.eye(k,dtype=np.float32)))/k;'
 else:new='k=(7,11,15)[i%3]; kernel=np.zeros((k,k),np.float32); kernel[k//2,:]=1/k;'
 # Test has new severity/kernel but horizontal blur existed in historical development;
 # report this as a shifted synthetic recipe, not universally unseen degradation.
 env=dict(vars(R18));exec(compile(src.replace(old,new),'<R19 synthetic>','exec'),env)
 return [(dict(x,key=split+':'+x['key'],group=split+':'+x['group'],split=split,stratum=x['stratum'].replace('diagonal_blur_noise','mixed_direction_blur_noise' if split=='cal' else 'horizontal_blur_noise')),im) for x,im in env['synthetic']()]

def real(cache,old):
 prior={x['group'] for x in old if x['group'].startswith('hiertext:')};orig=R18.annotation_choices;R18.N_REAL=50;R18.SEED=190403
 def choices(doc):
  filtered=dict(doc,annotations=[a for a in doc['annotations'] if 'hiertext:'+str(a['image_id']) not in prior])
  return orig(filtered)
 R18.annotation_choices=choices
 try:rows,prov=R18.real_rows(cache)
 finally:R18.annotation_choices=orig
 assert not {x['group'] for x,_ in rows}&prior
 return [(dict(x,split='test_real'),im) for x,im in rows],prov

def diagnostic(r,gt,cal):
 Pm,A=tables(r,cal);c=r['trace']['candidates'];b=r['baseline'];g=norm(gt);motion=norm(b['pred']['motion']);out=dict(key=r['key'],gt=g,baseline=b['text'],s2=motion,gt_in_pool=g in c,s2_correct=motion==g,final_correct=b['text']==g,source_tops=[c[int(p.argmax())] if a else None for p,a in zip(Pm,A)])
 if g in c:
  i,j=c.index(g),c.index(b['text']);w=np.asarray(cal['weights'])*A;w=w/w.sum();out.update(raw_source_margin=[float(p[i]-p[j]) if a else None for p,a in zip(Pm,A)],weighted_margin=(w*(Pm[:,i]-Pm[:,j])).tolist(),s2_support=float(Pm[1,i]) if A[1] else None,s2_top_correct=bool(A[1] and Pm[1].argmax()==i),full_s2_raw=r['trace']['raw_full'][1],spatial_s2_raw=r['trace']['raw_spatial'][1])
 return out

def verify_relocated_assets(paths, actual, expected, root):
 # Only these two YAML files are materialized from locked templates by replacing ROOT.
 # Reconstruct the exact R18 bytes; never accept a changed checkpoint or config value.
 ref_root=b'/tmp/cs406_joint_r16d2_20261204T024729Z/E2E_final'
 live_root=str(root.resolve()).encode()
 assert set(actual)==set(expected), ('asset key mismatch',sorted(actual),sorted(expected))
 comparable=dict(actual); audit={}
 for k in sorted(expected):
  mode='exact_bytes'; count=0
  if actual[k]!=expected[k] and k in ('r3_config','waterec_config'):
   data=Path(paths[k]).read_bytes(); count=data.count(live_root+b'/')
   assert count==2, ('unexpected workspace path occurrences',k,count)
   reference=data.replace(live_root+b'/',ref_root+b'/')
   comparable[k]=hashlib.sha256(reference).hexdigest(); mode='workspace_prefix_only'
  audit[k]=dict(mode=mode,actual_sha256=actual[k],reference_sha256=comparable[k],expected_sha256=expected[k],path_replacements=count)
  print('ASSET',k,mode,'PASS' if comparable[k]==expected[k] else 'FAIL',flush=True)
  assert comparable[k]==expected[k], ('asset hash mismatch',k,actual[k],comparable[k],expected[k])
 return comparable,dict(reference_root=ref_root.decode(),current_root=live_root.decode(),assets=audit)

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--root',type=Path,required=True);ap.add_argument('--out',type=Path,required=True);ap.add_argument('--cache',type=Path,required=True);a=ap.parse_args();root=a.root.resolve();out=a.out.resolve();out.mkdir(parents=True,exist_ok=False);os.chdir(root)
 for d in (root/'src',root/'scripts',root,P/'reference_source'):sys.path.insert(0,str(d))
 os.environ['PYTHONPATH']=os.pathsep.join([str(root/'src'),str(root/'scripts'),str(root),str(P/'reference_source'),os.environ.get('PYTHONPATH','')])
 try:
  import torch,cv2,yaml
  import r15_joint as R
  from run_d5 import preflight
  from verify_d5 import build_class
  from reuse_ar import reuse
  from str_e2e.system import STRSystem
  from str_e2e.backends.efficient_global import GlobalEfficient
  from str_e2e.backends.efficient_global_r15 import GlobalEfficientR15
  from str_e2e.backends.efficient_cache import rgb_key
  checked=preflight(root);assert torch.cuda.is_available();torch.set_num_threads(2);cv2.setNumThreads(1);torch.backends.cudnn.benchmark=False
  cfg=yaml.safe_load((root/'configs/system.local.yaml').read_text());cfg['device']='cuda:0';assert sha(cfg['assets']['official_checkpoint'])==load(P/'runtime_lock.json')['upstream_checkpoint_sha256']
  cal=load(P/'global_calibration.locked.json');r9=load(P/'r8_model_lock.json')['models']['matched_contrast'];old=read(P/'r18_manifest.jsonl');oldpred={r['key']:r for r in read(P/'r18_short_blur.jsonl')};assert len(old)==1000 and len(oldpred)==100
  oldlock=load(P/'r18_run_lock.json');assets={k:sha(v) for k,v in cfg['assets'].items() if Path(v).is_file()}
  reference_assets,relocation=verify_relocated_assets(cfg['assets'],assets,oldlock['assets'],root)
  dump(out/'asset_relocation_audit.json',relocation)
  print('R19_ASSET_LOCK_PASS',flush=True)
  assert sha(P/'global_calibration.locked.json')==oldlock['cal_sha256'] and sha(P/'r8_model_lock.json')==oldlock['r9_sha256']
  # Replay R18 short-blur exactly, or label each unavailable RGB reproduction.
  R18.SEED=18120426;R18.N_SYN=100;orig={x['key']:x for x in old};replay=[];replay_skips=[]
  for x,im in R18.synthetic():
   if x['key'] not in oldpred:continue
   if R18.digest(im)!=orig[x['key']]['rgb_sha256']:
    replay_skips.append(x['key']);continue
   replay.append((dict(orig[x['key']],split='replay'),im))
  dump(out/'replay_skips.json',replay_skips)
  train=synth(190401,100,'cal');test=synth(190402,50,'test_synth');ext,prov=real(a.cache,old)
  assert len(train)==600 and len(test)==300 and len(ext)==100
  assert prov['gt_sha256']==oldlock['external']['gt_sha256'] and prov['image_archive_sha256']==oldlock['external']['image_archive_sha256']
  oldstrings={norm(x['gt']) for x in old if x['group'].startswith('synth:')};trstrings={norm(x['gt']) for x,_ in train};testrings={norm(x['gt']) for x,_ in test};assert not (oldstrings&(trstrings|testrings) or trstrings&testrings)
  exact,near=R18.historical(root);exact.update({x['rgb_sha256']:'R18:'+x['key'] for x in old});new=R18.audit_rows(train+test+ext,exact,near)
  # Exclude whole groups for exact collisions; near duplicates retained only for sensitivity.
  splits={s:[(x,im) for x,im in new if x['split']==s and not x['exclude_exact_group']] for s in ['cal','test_synth','test_real']}
  assert not {x['group'] for x,_ in splits['cal']}&{x['group'] for s in ['test_synth','test_real'] for x,_ in splits[s]}
  with (out/'manifest.jsonl').open('x') as f:
   for x,_ in replay+new:journal(f,x)
  Adaptive,derived=build_class(GlobalEfficientR15);(out/'derived_backend.py').write_text(derived)
  dump(out/'run_lock.json',dict(protocol='R19 frozen candidate reliability calibration; R18 replay diagnostic only; fresh synthetic calibration and tests; source-disjoint HierText subset',sources={k:sha(v) for k,v in checked.items()},assets=assets,reference_assets=reference_assets,asset_relocation=relocation,external=prov,cal_sha256=sha(P/'global_calibration.locked.json'),r9_sha256=sha(P/'r8_model_lock.json'),historical_models_sha256=sha(P/'historical_models.json'),r18_manifest_sha256=sha(P/'r18_manifest.jsonl'),runner_sha256=sha(__file__),reliability_sha256=sha(P/'reliability.py'),manifest_sha256=sha(out/'manifest.jsonl'),derived_sha256=sha(out/'derived_backend.py'),counts={s:len(v) for s,v in splits.items()},replay_count=len(replay),replay_skips=len(replay_skips),gpu=torch.cuda.get_device_name(0)))
  with STRSystem(cfg) as system:
   base=GlobalEfficient(system);m=object.__new__(Adaptive);m.__dict__=base.__dict__.copy();m.r9_model=r9
   def capture(x,im):
    with reuse(m.w,rgb_key,'both'):b=R.e4(m,im,cal)
    r=dict(key=x['key'],source_group=x['group'],stratum=x['stratum'],split=x['split'],baseline=b,trace=m.d5_trace,image_features=image_features(im));tables(r,cal);return r
   def capture_split(s,rows):
    path=out/(s+'_blind.jsonl');result=[]
    with path.open('x') as f:
     for i,(x,im) in enumerate(rows):
      r=capture(x,im);journal(f,r);result.append(r)
      if (i+1)%20==0 or i+1==len(rows):print('R19',s,i+1,len(rows),flush=True)
    return result
   capture(splits['cal'][0][0],splits['cal'][0][1]) # warmup only
   rep=capture_split('replay',replay);diag=[]
   for r in rep:
    h=oldpred[r['key']];assert norm(r['baseline']['text'])==h['predictions']['ultimate_r9'] and r['baseline']['candidates']==h['pools']['ultimate_r9'] and norm(r['baseline']['pred']['motion'])==h['predictions']['s2'],('R18 parity',r['key']);diag.append(diagnostic(r,orig[r['key']]['gt'],cal))
   with (out/'replay_diagnostic.jsonl').open('x') as f:
    for d in diag:journal(f,d)
   tr=capture_split('cal',splits['cal']);seal={s:sha(out/s) for s in ['manifest.jsonl','run_lock.json','cal_blind.jsonl','replay_blind.jsonl','replay_diagnostic.jsonl','derived_backend.py']};dump(out/'pre_fit_seal.json',seal)
   # Only now join calibration labels. No R18 or test labels enter fit.
   gt={x['key']:x['gt'] for x,_ in splits['cal']};trainrows=[prepare(r,gt[r['key']],cal,True) for r in tr];models={};cv={}
   for name,cond in [('fresh_static',False),('fresh_conditional',True)]:models[name],cv[name]=select(trainrows,cond)
   hist=load(P/'historical_models.json')['models'];dump(out/'frozen_policy.json',dict(fresh=models,historical=hist,cv=cv,cal_capture_sha256=seal['cal_blind.jsonl']));policy_sha=sha(out/'frozen_policy.json')
   testraw={s:capture_split(s,splits[s]) for s in ['test_synth','test_real']};assert sha(out/'frozen_policy.json')==policy_sha
  # Evaluate all prespecified arms after blind test capture is sealed.
  dump(out/'test_capture_seal.json',{s:sha(out/s) for s in ['frozen_policy.json','test_synth_blind.jsonl','test_real_blind.jsonl']});metrics_out={};predpath=out/'test_predictions.jsonl'
  with predpath.open('x') as f:
   for s,rr in testraw.items():
    lab={x['key']:x for x,_ in splits[s]};scored=[];preds={k:[] for k in ['baseline','uniform_calibrated','historical_static','historical_conditional','fresh_static','fresh_conditional']}
    for r in rr:
     x=lab[r['key']];q=prepare(r,x['gt'],cal,True);h=prepare(r,x['gt'],cal,False);scored.append(q);p={'baseline':q['baseline'],'uniform_calibrated':q['c'][int(q['P'].sum(0).argmax())]};ww={}
     for k,v in models.items():z,w=predict(q,v);p[k]=q['c'][int(z.argmax())];ww[k]=w.tolist()
     for k,v in hist.items():z,w=predict(h,v);p['historical_'+k]=h['c'][int(z.argmax())];ww['historical_'+k]=w.tolist()
     for k,v in p.items():preds[k].append(v)
     journal(f,dict(key=r['key'],group=x['group'],stratum=x['stratum'],gt=x['gt'],near=bool(x['history_near_hits']),predictions=p,weights=ww))
    groups_near={x['group'] for x,_ in splits[s] if x['history_near_hits']}
    for scope in ['all','near_clean']:
     ids=[i for i,r in enumerate(scored) if scope=='all' or r['group'] not in groups_near];
     if not ids:continue
     for st in ['all']+sorted({scored[i]['stratum'] for i in ids}):
      jj=[i for i in ids if st=='all' or scored[i]['stratum']==st];metrics_out[s+'/'+scope+'/'+st]={k:metrics([scored[i] for i in jj],[p[i] for i in jj]) for k,p in preds.items()}
  dump(out/'evaluation.json',metrics_out);dump(out/'status.json',dict(status='R19_COMPLETE',policy_sha256=policy_sha,n_cal=len(tr),n_replay=len(rep),n_test={s:len(v) for s,v in testraw.items()}))
 except BaseException:
  dump(out/'status.json',dict(status='PARTIAL_OR_FAILED',traceback=traceback.format_exc()));raise
 finally:
  with zipfile.ZipFile(out.with_suffix('.zip'),'x',zipfile.ZIP_DEFLATED) as z:
   for f in sorted(out.iterdir()):
    if f.is_file():z.write(f,f.name)
if __name__=='__main__':main()
