"""Frozen external HierText recognition and freshly rendered stress test. No fitting."""
import argparse, contextlib, gzip, hashlib, io, json, os, random, re, sys, tarfile, time, traceback, urllib.request, zipfile
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageFilter
from rapidfuzz.distance.Levenshtein import distance
P=Path(__file__).resolve().parent
SEED=18120426
N_SYN=100  # per length stratum; three paired conditions
N_REAL=200 # per word/long-line stratum
GT_URL='https://raw.githubusercontent.com/google-research-datasets/hiertext/main/gt/test.jsonl.gz'
IMG_URL='https://open-images-dataset.s3.amazonaws.com/ocr/test.tgz'
def norm(s):return ''.join(c for c in str(s).casefold() if c in '0123456789abcdefghijklmnopqrstuvwxyz')
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def digest(im):return hashlib.sha256(f'{im.width}x{im.height}:'.encode()+im.tobytes()).hexdigest()
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False))
def emit(f,x):f.write(json.dumps(x,allow_nan=False)+'\n');f.flush()
def rank(s):return hashlib.sha256(f'R18:{SEED}:{s}'.encode()).digest()
def dhash(im):
 a=np.asarray(im.convert('L').resize((9,8),Image.Resampling.LANCZOS));return int.from_bytes(np.packbits(a[:,1:]>a[:,:-1]).tobytes(),'big')
def fonts():
 names=['DejaVuSans.ttf','DejaVuSerif.ttf','DejaVuSansMono.ttf','DejaVuSans-Bold.ttf','LiberationSerif-Italic.ttf']
 found=[]
 for name in names:
  paths=sorted(Path('/usr/share/fonts').rglob(name))
  if paths:found.append(paths[0])
 assert len(found)>=3, 'Install at least three of the declared fonts; no silent fallback'
 return found

def synthetic():
 import cv2
 fs=fonts(); rng=random.Random(SEED); alphabet='abcdefghijkmnopqrstuvwxyz23456789'; seen=set()
 for kind in ['short','long']:
  for i in range(N_SYN):
   length=rng.randint(5,12) if kind=='short' else rng.randint(26,65)
   text=''.join(rng.choice(alphabet) for _ in range(length));assert text not in seen;seen.add(text)
   font=fs[i%len(fs)]; f=ImageFont.truetype(str(font),40); box=f.getbbox(text); w=box[2]-box[0]+24; h=box[3]-box[1]+24
   clean=Image.new('RGB',(w,h),(240,240,240));ImageDraw.Draw(clean).text((12-box[0],12-box[1]),text,font=f,fill=(18,18,18))
   # unseen diagonal motion with additive deterministic sensor noise, not the old horizontal blur protocol
   k=9 if i%2 else 13; kernel=np.eye(k,dtype=np.float32)/k; a=cv2.filter2D(np.asarray(clean),-1,kernel,borderType=cv2.BORDER_REPLICATE);noise=np.random.default_rng(SEED+i+(10000 if kind=='long' else 0)).normal(0,3,a.shape[:2]);blur=Image.fromarray(np.clip(a.astype(float)+noise[:,:,None],0,255).astype(np.uint8))
   # affine shear + stroke/contrast variation, not claimed real artistic scenes
   styled=Image.new('RGB',(w+16,h+4),(36,50,74));ImageDraw.Draw(styled).text((12-box[0],12-box[1]),text,font=f,fill=(245,210,100),stroke_width=1,stroke_fill=(255,245,185));styled=styled.transform(styled.size,Image.Transform.AFFINE,(1,.24,-8,0,1,0),resample=Image.Resampling.BICUBIC,fillcolor=(36,50,74))
   for condition,im in [('clean',clean),('diagonal_blur_noise',blur),('styled',styled)]:
    group=f'synth:{kind}:{i:04d}';yield dict(key=group+':'+condition,group=group,stratum=f'synth_{kind}_{condition}',gt=text,font=str(font),font_sha256=sha(font)),im

def download(url,p):
 p=Path(p)
 if not p.exists():
  tmp=p.with_suffix(p.suffix+'.part');print('DOWNLOAD',url,flush=True)
  with urllib.request.urlopen(url,timeout=120) as src,tmp.open('wb') as f:
   while b:=src.read(1024*1024):f.write(b)
  tmp.replace(p)
 return p

def annotation_choices(doc):
 pools={'word':[], 'long_line':[]}
 for a in doc['annotations']:
  sid=str(a['image_id']); cand={k:[] for k in pools}
  for pi,para in enumerate(a['paragraphs']):
   for li,line in enumerate(para['lines']):
    for kind,items in [('long_line',[(0,line)]),('word',list(enumerate(line['words'])))]:
     for wi,x in items:
      gt=x.get('text','');v=x.get('vertices',[]);s=norm(gt)
      if not x.get('legible') or x.get('handwritten') or x.get('vertical') or len(v)<4:continue
      if not re.fullmatch(r'[\x20-\x7e]+',gt):continue
      if not (3<=len(s)<=20 if kind=='word' else 26<=len(s)<=100):continue
      vs=np.asarray(v,float);lo=vs.min(0);hi=vs.max(0)
      if hi[0]-lo[0]<24 or hi[1]-lo[1]<12 or (hi[0]-lo[0])/(hi[1]-lo[1])<1.2:continue
      key=f'hiertext:{sid}:{kind}:{pi}:{li}:{wi}'
      cand[kind].append(dict(key=key,group='hiertext:'+sid,source_id=sid,stratum='hiertext_'+kind,gt=gt,vertices=v,expected_size=[a['image_width'],a['image_height']]))
  for k in pools:
   if cand[k]:pools[k].append(min(cand[k],key=lambda x:rank(x['key'])))
 assert all(len(v)>=N_REAL for v in pools.values()),{k:len(v) for k,v in pools.items()}
 return [x for k,v in pools.items() for x in sorted(v,key=lambda x:rank(x['key']))[:N_REAL]]

def real_rows(cache):
 cache.mkdir(exist_ok=True,parents=True);gt=download(GT_URL,cache/'test.jsonl.gz');tar=download(IMG_URL,cache/'test.tgz')
 with gzip.open(gt,'rt') as f:doc=json.load(f)
 selected=annotation_choices(doc); needed={Path(x['source_id']).stem for x in selected}; images={}
 # Read only chosen image members; no unsafe archive extraction.
 with tarfile.open(tar,'r|gz') as t:
  for m in t:
   sid=Path(m.name).stem
   if m.isfile() and sid in needed and Path(m.name).suffix.lower() in ('.jpg','.jpeg','.png'):
    assert sid not in images;images[sid]=t.extractfile(m).read()
 assert set(images)==needed,(len(images),len(needed))
 rows=[]
 for x in selected:
  b=images[Path(x['source_id']).stem];im=Image.open(io.BytesIO(b)).convert('RGB');assert list(im.size)==x['expected_size'],(x['key'],im.size,x['expected_size'])
  v=np.asarray(x['vertices']);lo=np.floor(v.min(0)).astype(int);hi=np.ceil(v.max(0)).astype(int);box=(max(0,int(lo[0])),max(0,int(lo[1])),min(im.width,int(hi[0])),min(im.height,int(hi[1])));assert box[2]>box[0] and box[3]>box[1]
  rows.append((dict(x,original_sha256=hashlib.sha256(b).hexdigest(),bbox=box),im.crop(box)))
 return rows,dict(gt_url=GT_URL,gt_sha256=sha(gt),image_url=IMG_URL,image_archive_sha256=sha(tar),annotation_info=doc.get('info'))

def historical(root):
 import lmdb
 from evaluate_unified_e2e_v1 import DATA,read_item
 expected=json.loads(gzip.decompress((P/'historical_hashes.json.gz').read_bytes()));found={}; near=[]
 for ds in sorted(DATA):
  if ds not in expected:continue
  with lmdb.open(str(DATA[ds][0]),readonly=True,lock=False,readahead=False) as e,e.begin() as tx:
   assert len(expected[ds])==DATA[ds][1]
   for i,h in enumerate(expected[ds]):
    im,_=read_item(tx,i);actual=digest(im);assert actual==h,(ds,i,actual,h);found[actual]=f'{ds}:{i}';near.append((dhash(im),im.width/im.height,f'{ds}:{i}'))
 assert len(near)==9289;return found,near

def audit_rows(rows,exact,near):
 out=[];exact_groups=set();new={}
 for x,im in rows:
  h=digest(im);dh=dhash(im);ratio=im.width/im.height
  match=exact.get(h); hits=[k for v,r,k in near if .8<=ratio/r<=1.25 and (dh^v).bit_count()<=4]
  # Detect exact duplicates across new source groups, not legitimate paired variants.
  if h in new and new[h]!=x['group']:exact_groups.update([new[h],x['group']])
  new[h]=x['group']
  if match:exact_groups.add(x['group'])
  out.append((dict(x,rgb_sha256=h,history_exact=match,history_near_hits=hits),im))
 return [(dict(x,exclude_exact_group=x['group'] in exact_groups),im) for x,im in out]

def metrics(rows):
 arms=sorted(rows[0]['predictions']);result=[];comparisons=[]
 for subset in ['all_exact_clean','near_sensitivity']:
  near_groups={r['group'] for r in rows if r['history_near_hits']}
  eligible=[r for r in rows if not r['exclude_exact_group'] and (subset=='all_exact_clean' or r['group'] not in near_groups)]
  strata=sorted({r['stratum'] for r in eligible})
  for st in strata+['hiertext_all','synth_all']:
   q=[r for r in eligible if r['stratum']==st or (st.endswith('_all') and r['stratum'].startswith(st[:-3]))]
   if not q:continue
   g=[norm(r['gt']) for r in q];assert all(g);n=len(q);chars=sum(map(len,g));err={a:np.array([distance(norm(r['predictions'][a]),t) for r,t in zip(q,g)]) for a in arms}
   for a in arms:
    times=[r['timing_ms'][a] for r in q if a in r['timing_ms']]; cov=[t in r['pools'][a] for r,t in zip(q,g) if a in r['pools']]
    result.append(dict(subset=subset,stratum=st,arm=a,n=n,groups=len({r['group'] for r in q}),correct=int((err[a]==0).sum()),accuracy=100*float((err[a]==0).mean()),cer=100*int(err[a].sum())/chars,errors=int(err[a].sum()),coverage=100*sum(cov)/len(cov) if cov else None,mean_ms=float(np.mean(times)) if times else None,p95_ms=float(np.percentile(times,95)) if times else None))
   groups=sorted({r['group'] for r in q});ix={k:i for i,k in enumerate(groups)};ids=np.array([ix[r['group']] for r in q]);count=np.bincount(ids,minlength=len(groups));ch=np.bincount(ids,weights=list(map(len,g)),minlength=len(groups));rng=np.random.default_rng(SEED);draw=rng.integers(0,len(groups),(5000,len(groups)))
   for a,b in [('ultimate','native'),('ultimate_r9','ultimate')]:
    de=(err[a]==0).astype(int)-(err[b]==0).astype(int);dc=err[a]-err[b];ac=np.bincount(ids,weights=de,minlength=len(groups));ce=np.bincount(ids,weights=dc,minlength=len(groups));ci=lambda x,y:list(map(float,np.percentile(100*x[draw].sum(1)/y[draw].sum(1),[2.5,97.5])))
    comparisons.append(dict(subset=subset,stratum=st,arm=a,baseline=b,n=n,groups=len(groups),rescue=int((de==1).sum()),regression=int((de==-1).sum()),accuracy_delta_pp=100*float(de.mean()),cer_delta_pp=100*float(dc.sum())/chars,accuracy_ci=ci(ac,count),cer_ci=ci(ce,ch)))
 return dict(metrics=result,paired=comparisons)

def main():
 from run_d2 import preflight,load
 a=argparse.ArgumentParser();a.add_argument('--root',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--cache',type=Path,required=True);a.add_argument('--synthetic-only',action='store_true');args=a.parse_args();root=args.root.resolve();out=args.out.resolve();out.mkdir(exist_ok=False,parents=True);os.chdir(root)
 for d in (root/'src',root/'scripts',root,P/'reference_source'):sys.path.insert(0,str(d))
 try:
  import torch,cv2,yaml
  import r15_joint as R
  from str_e2e.system import STRSystem
  from str_e2e.backends.efficient_global import GlobalEfficient
  from str_e2e.backends.efficient_global_r15 import GlobalEfficientR15
  checked=preflight(root);assert torch.cuda.is_available();torch.set_num_threads(2);cv2.setNumThreads(1);torch.backends.cudnn.benchmark=False
  cfg=yaml.safe_load((root/'configs/system.local.yaml').read_text());cfg['device']='cuda:0';assert sha(cfg['assets']['official_checkpoint'])==load(P/'runtime_lock.json')['upstream_checkpoint_sha256']
  cal=load(P/'global_calibration.locked.json');r9=load(P/'r8_model_lock.json')['models']['matched_contrast'];rows=list(synthetic());provenance=None
  if not args.synthetic_only:
   real,provenance=real_rows(args.cache);rows+=real
  exact,near=historical(root);rows=audit_rows(rows,exact,near);assert len({x['key'] for x,_ in rows})==len(rows)
  dump(out/'run_lock.json',dict(protocol='R18 frozen external test + fresh synthetic stress, no test tuning',seed=SEED,n=len(rows),synthetic_only=args.synthetic_only,external=provenance,history_n=len(near),history_hash_list_sha256=sha(P/'historical_hashes.json.gz'),sources={k:sha(v) for k,v in checked.items()},runner_sha256=sha(__file__),cal_sha256=sha(P/'global_calibration.locked.json'),r9_sha256=sha(P/'r8_model_lock.json'),gpu=torch.cuda.get_device_name(0),assets={k:sha(v) for k,v in cfg['assets'].items() if Path(v).is_file()},near_rule='dHash64 <=4 and aspect ratio within 0.8..1.25; sensitivity only'))
  with (out/'manifest.jsonl').open('x') as f:
   for x,_ in rows:emit(f,x)
  # Freeze manifest before any inference; labels never passed to inference function.
  with STRSystem(cfg) as system:
   base=GlobalEfficient(system);full=object.__new__(GlobalEfficientR15);full.__dict__=base.__dict__.copy();full.r9_model=r9
   def execute(im,m):
    torch.cuda.synchronize();t=time.perf_counter();r=R.e4(m,im,cal);torch.cuda.synchronize();return r,(time.perf_counter()-t)*1000
   execute(rows[0][1],base);execute(rows[0][1],full)
   with (out/'blind.jsonl').open('x') as f:
    for i,(x,im) in enumerate(rows):
     order=['ultimate','ultimate_r9'] if i%2==0 else ['ultimate_r9','ultimate'];outcomes={k:execute(im,base if k=='ultimate' else full) for k in order};b,bt=outcomes['ultimate'];r,rt=outcomes['ultimate_r9'];assert R.norm(b['pred']['b0'])==R.norm(r['pred']['b0']),x['key']
     pred=dict(native=b['pred']['b0'],s2=b['pred']['motion'],art_fuse=b['pred']['fuse'],scope_v4=b['pred']['scope'],scope_r9=r['r9']['r9'],ultimate=b['text'],ultimate_r9=r['text']);emit(f,dict(key=x['key'],predictions={k:norm(v) for k,v in pred.items()},raw_predictions=pred,pools={k:[norm(s) for s in z['candidates']] for k,z in [('ultimate',b),('ultimate_r9',r)]},timing_ms=dict(ultimate=bt,ultimate_r9=rt),order=order))
     if (i+1)%20==0:print('R18',i+1,len(rows),flush=True)
  dump(out/'seal.json',{k:sha(out/k) for k in ['run_lock.json','manifest.jsonl','blind.jsonl']});blind={r['key']:r for r in map(json.loads,(out/'blind.jsonl').open())};assert len(blind)==len(rows);scored=[dict(x,**{k:v for k,v in blind[x['key']].items() if k!='key'}) for x,_ in rows];dump(out/'evaluation.json',metrics(scored));dump(out/'status.json',dict(status='R18_SYNTHETIC_ONLY' if args.synthetic_only else 'R18_COMPLETE',n=len(rows),seal_sha256=sha(out/'seal.json')))
 except BaseException:
  dump(out/'status.json',dict(status='PARTIAL_OR_FAILED',traceback=traceback.format_exc()));raise
 finally:
  with zipfile.ZipFile(out.with_suffix('.zip'),'x',zipfile.ZIP_DEFLATED) as z:
   for f in sorted(out.iterdir()):
    if f.is_file():z.write(f,f.name)
if __name__=='__main__':main()
