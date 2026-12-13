"""V2: screen all eligible official-test source groups before selecting fixed quotas. No model inference."""
import argparse, collections, hashlib, io, json, math, os, re, tarfile, zipfile
from pathlib import Path
import numpy as np
from PIL import Image
import cv2

def sha(b):return hashlib.sha256(b).hexdigest()
def rgb(im):return sha(f'{im.width}x{im.height}:'.encode()+im.convert('RGB').tobytes())
def file_sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def widths(h):
    k=[max(3,2*int(math.floor(h*f/2+.5))+1) for f in (.08,.18,.30)];k[1]=max(k[0]+2,k[1]);k[2]=max(k[1]+2,k[2]);return k
def blur(im,k,deg):
    kernel=np.zeros((k,k),np.uint8);c=(k-1)/2;t=math.radians(deg);a=(int(round(c-c*math.cos(t))),int(round(c-c*math.sin(t))));b=(int(round(c+c*math.cos(t))),int(round(c+c*math.sin(t))));cv2.line(kernel,a,b,1,1);w=kernel.astype(np.float32)/kernel.sum();return Image.fromarray(cv2.filter2D(np.asarray(im),-1,w,borderType=cv2.BORDER_REPLICATE))
def angle(group):return int(sha(('CS406-STUDENT-P2-v1:'+group).encode())[:8],16)%180

def acquire(plan,ref,out,hier_iter,art_iter):
    out.mkdir(parents=True,exist_ok=True);(out/'crops').mkdir(exist_ok=True)
    known_crop=set(ref['crop']);known_source=set(ref['source']);assert len(plan)==len({r['id'] for r in plan})==len({r['group'] for r in plan})
    found=set();seen=set();seen_source=set();records=[];issues=[]
    # No GT or prediction-dependent replacements if a planned sample fails.
    def accept(r,b):
        key=r['id'];assert key not in found,('duplicate archive member',key);found.add(key)
        rawsha=sha(b);im=Image.open(io.BytesIO(b)).convert('RGB');srgb=rgb(im)
        if 'expected_size' in r and list(im.size)!=r['expected_size']:
            issues.append({'id':key,'reason':'source_size_mismatch','size':list(im.size)});return
        crop=im.crop(r['bbox']) if 'bbox' in r else im
        if crop.width<12 or crop.height<12:
            issues.append({'id':key,'reason':'crop_too_small'});return
        base=rgb(crop)
        if rawsha in known_source or srgb in known_source or base in known_crop or base in seen or srgb in seen_source:
            issues.append({'id':key,'reason':'exact_overlap'});return
        # Retain clean and one moderate blurred view for each base; group split unchanged.
        k=widths(crop.height)[1];a=angle(r['group']);views=[('clean',crop,0,None),('blur_moderate',blur(crop,k,a),k,a)]
        hashes=[rgb(v) for _,v,_,_ in views]
        if len(set(hashes))!=2 or any(h in known_crop or h in seen for h in hashes):
            issues.append({'id':key,'reason':'duplicate_view'});return
        seen.update(hashes);seen_source.add(srgb)
        for (tag,v,k,a),h in zip(views,hashes):
            vid=key+'::'+tag;fn='crops/'+sha(vid.encode())+'.png';v.save(out/fn)
            records.append(dict(r,base_id=key,key=vid,file=fn,original_sha256=rawsha,source_rgb_sha256=srgb,rgb_sha256=h,size=list(v.size),view=tag,blur_kernel_width=k,blur_angle_deg=a))
    for r,b in hier_iter:accept(r,b)
    for r,b in art_iter:accept(r,b)
    missing=sorted(set(r['id'] for r in plan)-found)
    issues.extend({'id':k,'reason':'missing_archive_member'} for k in missing)
    records.sort(key=lambda r:r['key']);manifest=[{k:v for k,v in r.items() if k not in ('gt','gt_raw')} for r in records];labels=[{'key':r['key'],'gt':r['gt'],'gt_raw':r['gt_raw']} for r in records]
    for name,rs in [('manifest.jsonl',manifest),('labels.jsonl',labels),('issues.jsonl',issues)]:
        with (out/name).open('w') as f:
            for r in rs:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    assert len(records)==len({r['key'] for r in records})==len({r['rgb_sha256'] for r in records})
    assert not ({r['group'] for r in records if r['partition']=='train'} & {r['group'] for r in records if r['partition']=='internal_val'})
    report={'status':'P2_PIXEL_PILOT_COMPLETE' if not issues and len(records)==2*len(plan) else 'P2_PIXEL_PILOT_INCOMPLETE','planned_base':len(plan),'found_base':len(found),'accepted_base':len(records)//2,'observations':len(records),'issues':len(issues),'counts':dict(collections.Counter(r['partition']+':'+r['bucket']+':'+r['view'] for r in records)),'hashes':{n:file_sha(out/n) for n in ('manifest.jsonl','labels.jsonl','issues.jsonl')},'limitations':['Exact RGB/source-hash checks against available historical registry only','Near-duplicate and upstream checkpoint training overlap not certified','Crop-level identity for WordArt','No neural inference or training']}
    (out/'report.json').write_text(json.dumps(report,indent=2));return report

def hier_rows(path,plan):
    ix={r['source_id']:r for r in plan if r['source']=='hiertext_test'}
    # Stream only selected members; no tar extraction. Full official archive is read.
    with tarfile.open(path,'r|gz') as t:
        for m in t:
            p=Path(m.name)
            if m.isfile() and p.stem in ix and p.suffix.lower() in ('.jpg','.jpeg','.png'):
                yield ix[p.stem],t.extractfile(m).read()
def art_rows(path,plan):
    ix={r['source_id']:r for r in plan if r['source']=='wordart15_testA'}
    # Train archive from official link; unique filename join. Never extract archive paths.
    with zipfile.ZipFile(path) as z:
        index=collections.defaultdict(list)
        for n in z.namelist():
            p=Path(n)
            if p.suffix.lower() in ('.png','.jpg','.jpeg','.bmp'):
                index[p.name].append(n)
        for sid,r in ix.items():
            if sid in index:
                if len(index[sid])!=1:raise ValueError(('ambiguous WordArt member',sid,index[sid]))
                yield r,z.read(index[sid][0])

import gzip
from p2b_data import open_p2a, MANIFEST_SHA, LABEL_SHA
SEED='CS406_FINAL_ACCEPT_20261207_V1:'
def rank(s):return sha((SEED+s).encode())
def norm(s):return re.sub('[^a-z0-9]','',s.lower())
def min_steps(s):return len(s)+sum(a==b for a,b in zip(s,s[1:]))
def docs(f):
    # Exact format of the locked pretty-printed official annotation file. Stream one scene at a time.
    found=False; buf=None
    for line in f:
        if not found:
            if line.strip()=='"annotations": [':found=True
            continue
        if buf is None:
            if line.rstrip()=='    {':buf=[line]
            elif line.strip()==']':break
        else:
            buf.append(line)
            if line.rstrip() in ('    },','    }'):
                yield json.loads(''.join(buf).rstrip().rstrip(','));buf=None
    assert found and buf is None

def choose(r):return min(r,key=lambda x:rank(x['id']))
def box(v):
    if len(v)<4:return None
    x,y=zip(*v);return [math.floor(min(x)),math.floor(min(y)),math.ceil(max(x)),math.ceil(max(y))]
def eligible(item,lo,hi,sz):
    raw=item.get('text',''); gt=norm(raw)
    if not item.get('legible') or item.get('vertical') or item.get('handwritten') or not re.fullmatch(r'[\x20-\x7e]+',raw) or not lo<=len(gt)<=hi or min_steps(gt)>256:return None
    b=box(item.get('vertices',[]))
    if not b:return None
    b=[max(0,b[0]),max(0,b[1]),min(sz[0],b[2]),min(sz[1],b[3])]; w,h=b[2]-b[0],b[3]-b[1]
    if w<24 or h<12 or w/h<1.2:return None
    return {'gt_raw':raw,'gt':gt,'bbox':b,'vertices':item['vertices'],'min_steps':min_steps(gt)}

QUOTAS={'long_56_100':50,'long_26_55':100,'word':150,'artistic':150}
REF_SHA='c0c713b8d2be9f3cb6f02a4f13fdaad6b5104622458ee7cd85a668d916a08e47'
def get_refs(p2a):
    p2a=Path(p2a)
    with open_p2a(p2a) as z:
        b=z.read('output/manifest.jsonl');assert sha(b)==MANIFEST_SHA
        train=[json.loads(l) for l in b.splitlines()]
    if p2a.is_file():
        with zipfile.ZipFile(p2a) as z: raw=z.read('source/reference_hashes.json')
    else:
        candidates=[p2a/'source/reference_hashes.json',p2a.parent/'source/reference_hashes.json',p2a.parent/'reference_hashes.json']
        match=[p for p in candidates if p.is_file() and file_sha(p)==REF_SHA]
        if not match:
            match=[p for p in Path('/kaggle/input').rglob('reference_hashes.json') if file_sha(p)==REF_SHA]
        assert match,'Missing exact historical registry: use full P2A dataset, including source folder'
        raw=match[0].read_bytes()
    assert sha(raw)==REF_SHA
    ref=json.loads(raw);crop=set(ref['crop']);source=set(ref['source'])
    for r in train:
        crop.add(r['rgb_sha256']);source.update(r[k] for k in ('original_sha256','source_rgb_sha256') if r.get(k))
    ref.update(crop=sorted(crop),source=sorted(source))
    ids=json.loads((Path(__file__).parent/'historical_ids.json').read_text())
    h=set(ids['hiertext']);a=set(ids['wordart_basenames'])
    for r in train:
        if r['group'].startswith('hiertext:'):h.add(r['source_id'])
        elif r['group'].startswith('wordart15:'):a.add(r['source_id'])
    return ref,h,a
def plan_test(hier_gt,art_gt,h,a):
    pool=collections.defaultdict(list)
    with gzip.open(hier_gt,'rt',encoding='utf-8') as f: annotations=json.load(f)['annotations']
    assert len(annotations)==1634,('unexpected official test scene count',len(annotations))
    assert len({r['image_id'] for r in annotations})==1634
    for im in annotations:
        sid=im['image_id']
        if sid in h:continue
        sz=[im['image_width'],im['image_height']];by=collections.defaultdict(list)
        for pi,p in enumerate(im['paragraphs']):
            for li,line in enumerate(p['lines']):
                for co,lo,hi in [('long_26_55',26,55),('long_56_100',56,100)]:
                    x=eligible(line,lo,hi,sz)
                    if x:by[co].append(dict(x,id=f'hiertext:{sid}:line:{pi}:{li}',group='hiertext:'+sid,source_id=sid,source='hiertext_test',bucket=co,expected_size=sz))
                for wi,w in enumerate(line.get('words',[])):
                    x=eligible(w,3,15,sz)
                    if x:by['word'].append(dict(x,id=f'hiertext:{sid}:word:{pi}:{li}:{wi}',group='hiertext:'+sid,source_id=sid,source='hiertext_test',bucket='word',expected_size=sz))
        for co,v in by.items():pool[co].append(choose(v))
    del annotations
    for l in Path(art_gt).read_text(encoding='utf-8-sig').splitlines():
        if not l.strip():continue
        fn,raw=l.split(maxsplit=1);gt=norm(raw);name=Path(fn).name
        if name in a or not re.fullmatch(r'[\x20-\x7e]+',raw) or not 3<=len(gt)<=100 or min_steps(gt)>256:continue
        pool['artistic'].append(dict(id='wordart15:testA:'+name,group='wordart15:testA:'+name,source_id=name,source='wordart15_testA',bucket='artistic',archive_path=fn,gt_raw=raw,gt=gt,min_steps=min_steps(gt)))
    return pool

def screen_and_select(pool,ref,hier_archive,art_archive):
    """Deterministic eligibility-only reserve scan. No scores or predictions."""
    known_source=set(ref['source']);known_crop=set(ref['crop'])
    by_scene=collections.defaultdict(list)
    for co in ('long_56_100','long_26_55','word'):
        for r in pool[co]:by_scene[r['source_id']].append(r)
    art=collections.defaultdict(list)
    for r in pool['artistic']:art[r['source_id']].append(r)
    assert all(len(v)==1 for v in art.values()),'duplicate WordArt label filenames'
    valid=collections.defaultdict(list);rejections=collections.Counter()
    visited=set()
    def screen(rows,b):
        rawsha=sha(b)
        for r in rows:
            assert r['id'] not in visited,('duplicate archive member',r['id'])
            visited.add(r['id'])
        if rawsha in known_source:
            for r in rows:rejections[(r['bucket'],'historical_source_bytes')]+=1
            return
        im=Image.open(io.BytesIO(b)).convert('RGB');srgb=rgb(im)
        if srgb in known_source:
            for r in rows:rejections[(r['bucket'],'historical_source_rgb')]+=1
            return
        for r in rows:
            co=r['bucket']
            if 'expected_size' in r and list(im.size)!=r['expected_size']:
                rejections[(co,'source_size_mismatch')]+=1;continue
            crop=im.crop(r['bbox']) if 'bbox' in r else im
            if crop.width<12 or crop.height<12:
                rejections[(co,'crop_too_small')]+=1;continue
            base=rgb(crop)
            if base in known_crop:
                rejections[(co,'historical_crop_rgb')]+=1;continue
            blurred=rgb(blur(crop,widths(crop.height)[1],angle(r['group'])))
            if blurred==base or blurred in known_crop:
                rejections[(co,'duplicate_or_historical_blur')]+=1;continue
            valid[co].append((r,srgb,rawsha,base,blurred))
    with tarfile.open(hier_archive,'r|gz') as t:
        for m in t:
            p=Path(m.name)
            if m.isfile() and p.stem in by_scene and p.suffix.lower() in ('.jpg','.jpeg','.png'):
                screen(by_scene[p.stem],t.extractfile(m).read())
    with zipfile.ZipFile(art_archive) as zz:
        ix=collections.defaultdict(list)
        for n in zz.namelist():
            p=Path(n)
            if p.suffix.lower() in ('.png','.jpg','.jpeg','.bmp') and p.name in art:ix[p.name].append(n)
        for name,rows in art.items():
            if name not in ix:continue
            assert len(ix[name])==1,('ambiguous WordArt member',name)
            screen(rows,zz.read(ix[name][0]))
    for co,rows in pool.items():
        for r in rows:
            if r['id'] not in visited:rejections[(co,'missing_archive_member')]+=1
    selected=[];used=set();seen_source=set();seen_raw=set();seen_crop=set()
    for co,n in QUOTAS.items():
        taken=0
        for r,srgb,rawsha,base,blurred in sorted(valid[co],key=lambda v:rank('select:'+v[0]['id'])):
            if taken==n:break
            if r['group'] in used or srgb in seen_source or rawsha in seen_raw or base in seen_crop or blurred in seen_crop:
                rejections[(co,'within_selected_overlap')]+=1;continue
            used.add(r['group']);seen_source.add(srgb);seen_raw.add(rawsha);seen_crop.update((base,blurred))
            selected.append(dict(r,partition='final_holdout'));taken+=1
    screen_report=dict(protocol='V2_all_eligible_source_groups_before_hash_filtered_selection',
        candidate_rule='one annotation-ranked crop per source and stratum; all eligible source groups screened',
        candidate_counts={k:len(pool[k]) for k in QUOTAS},
        hash_eligible_counts={k:len(valid[k]) for k in QUOTAS},
        selected_counts=dict(collections.Counter(r['bucket'] for r in selected)),
        rejections={k+':'+v:n for (k,v),n in sorted(rejections.items())},
        visited_candidates=len(visited),
        no_inference=True)
    assert len(selected)==len(used)
    return selected,screen_report
def main():
    p=argparse.ArgumentParser()
    for key in ('p2a','hier-gt','art-gt','hier-archive','art-archive','out'):p.add_argument('--'+key,required=True,type=Path)
    a=p.parse_args();assert not a.out.exists();a.out.mkdir(parents=True)
    ref,h,art=get_refs(a.p2a);pool=plan_test(a.hier_gt,a.art_gt,h,art)
    plan,screen=screen_and_select(pool,ref,a.hier_archive,a.art_archive)
    (a.out/'reserve_screen.json').write_text(json.dumps(screen,indent=2));print('FINAL_RESERVE_SCREEN',screen,flush=True)
    assert plan,'No nonoverlapping eligible test crops'
    # Manifest/labels locked before any inference. Exact duplicates rejected, no score-driven replacement.
    (a.out/'plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2))
    rep=acquire(plan,ref,a.out,hier_rows(a.hier_archive,plan),art_rows(a.art_archive,plan))
    m=[json.loads(l) for l in (a.out/'manifest.jsonl').read_text().splitlines()]
    counts=collections.Counter(r['bucket'] for r in m)
    assert rep['issues']==0 and len(m)==2*len(plan),('second-pass integrity mismatch',rep)
    coverage_complete=all(counts[k]>=math.ceil(.9*2*v) for k,v in QUOTAS.items())
    if not coverage_complete:print('FINAL_COVERAGE_INCOMPLETE: diagnostic only',dict(counts),flush=True)
    assert all(r['partition']=='final_holdout' for r in m)
    blind=[{k:r[k] for k in ('key','group','bucket','view','file','size','rgb_sha256')} for r in m]
    with (a.out/'blind_manifest.jsonl').open('x') as f:
        for r in blind:f.write(json.dumps(r)+'\n')
    lock=dict(scope='Fresh selected official test crops; exact registry and source-ID exclusion only. Upstream checkpoint exposure and near-duplicates not certified. WordArt is crop-level identity only.',planned=QUOTAS,coverage_complete=coverage_complete,selection_protocol='V2_all_eligible_source_groups_before_hash_filtered_selection',accepted_counts=dict(counts),n=len(blind),groups=len({r['group'] for r in blind}),issues=rep['issues'],selection_seed=SEED,
        files={n:file_sha(a.out/n) for n in ('manifest.jsonl','labels.jsonl','blind_manifest.jsonl','plan.json','issues.jsonl','reserve_screen.json')},
        downloads={str(p):file_sha(p) for p in (a.hier_gt,a.art_gt,a.hier_archive,a.art_archive)},known_hiertext_ids=len(h),known_wordart_basenames=len(art),reference_crop_count=len(ref['crop']),reference_source_count=len(ref['source']))
    (a.out/'data_lock.json').write_text(json.dumps(lock,indent=2));print('FINAL_HOLDOUT_LOCKED',lock,flush=True)
if __name__=='__main__':main()
