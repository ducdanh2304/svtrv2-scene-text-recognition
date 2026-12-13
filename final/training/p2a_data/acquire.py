"""P2 corpus pilot. No model inference, no training. Official train images only."""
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
    ix={r['source_id']:r for r in plan if r['source']=='hiertext_train'}
    # Stream only selected members; no tar extraction. Full official archive is read.
    with tarfile.open(path,'r|gz') as t:
        for m in t:
            p=Path(m.name)
            if m.isfile() and p.stem in ix and p.suffix.lower() in ('.jpg','.jpeg','.png'):
                yield ix[p.stem],t.extractfile(m).read()
def art_rows(path,plan):
    ix={r['source_id']:r for r in plan if r['source']=='wordart15_train'}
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
def main():
    p=argparse.ArgumentParser();p.add_argument('--plan',required=True);p.add_argument('--references',required=True);p.add_argument('--hiertext',required=True);p.add_argument('--wordart',required=True);p.add_argument('--out',required=True);a=p.parse_args()
    plan=json.loads(Path(a.plan).read_text());ref=json.loads(Path(a.references).read_text());out=Path(a.out)
    assert file_sha(a.plan)=='9e8acce1b81450e0d7f994fd71345665a6adeddf08beff44422a985acf35f092'
    assert file_sha(a.references)=='c0c713b8d2be9f3cb6f02a4f13fdaad6b5104622458ee7cd85a668d916a08e47'
    print(json.dumps(acquire(plan,ref,out,hier_rows(a.hiertext,plan),art_rows(a.wordart,plan)),indent=2))
if __name__=='__main__':main()
