"""P4B official TextOCR validation input. Selection uses annotation only, never predictions."""
import hashlib, io, re, tarfile, zipfile
from pathlib import Path
from collections import defaultdict
import numpy as np
from PIL import Image
import run_r18 as R18
SEED='CS406-P4B-TextOCR-val-frozen-v1:'
CAP=250
GT_URL='https://dl.fbaipublicfiles.com/textvqa/data/textocr/TextOCR_0.1_val.json'
IMG_URL='https://dl.fbaipublicfiles.com/textvqa/images/train_val_images.zip'
STRATA=('textocr_short','textocr_longer')
def rank(key):return hashlib.sha256((SEED+key).encode()).digest()

def choose(doc,prior,cap=CAP):
    old={str(r['source_id']).lower() for r in prior['real']}
    pools={s:[] for s in STRATA}; excluded=0
    assert all(isinstance(doc[k],dict) for k in ('imgs','anns','imgToAnns'))
    for sid,im in doc['imgs'].items():
        sid=str(sid);name=Path(im['file_name']).name
        if sid.lower() in old or Path(name).stem.lower() in old:
            excluded+=1;continue
        assert int(im['width'])>0 and int(im['height'])>0
        c={s:[] for s in STRATA}
        for aid in doc['imgToAnns'].get(sid,[]):
            aid=str(aid);a=doc['anns'][aid];gt=a.get('utf8_string','');s=R18.norm(gt)
            if not isinstance(gt,str) or not re.fullmatch(r'[\x20-\x7e]+',gt) or not 3<=len(s)<=100:continue
            if 'img_id' in a:assert str(a['img_id'])==sid
            v=np.asarray(a['points'],float).reshape(-1,2)
            if len(v)<4 or not np.isfinite(v).all():continue
            lo=np.floor(v.min(0)).astype(int);hi=np.ceil(v.max(0)).astype(int)
            box=[max(0,int(lo[0])),max(0,int(lo[1])),min(int(im['width']),int(hi[0])),min(int(im['height']),int(hi[1]))]
            w,h=box[2]-box[0],box[3]-box[1]
            if w<24 or h<12 or w/h<1.2:continue
            st=STRATA[0] if len(s)<=8 else STRATA[1];key=f'textocr:val:{sid}:{aid}'
            c[st].append(dict(key=key,group='textocr:'+sid,source_id=sid,file_name=name,annotation_id=aid,stratum=st,gt=gt,bbox=box,expected_size=[int(im['width']),int(im['height'])]))
        for st,rr in c.items():
            if rr:pools[st].append(min(rr,key=lambda r:rank(r['key'])))
    longer=sorted(pools[STRATA[1]],key=lambda r:rank(r['key']))[:cap];used={r['group'] for r in longer}
    short=sorted([r for r in pools[STRATA[0]] if r['group'] not in used],key=lambda r:rank(r['key']))[:cap]
    out=longer+short;assert len({r['group'] for r in out})==len(out) and len({r['file_name'] for r in out})==len(out)
    return out,dict(eligible={s:len(v) for s,v in pools.items()},excluded_prior_source_ids=excluded,selected={s:sum(r['stratum']==s for r in out) for s in STRATA})

def crops(rows,archive):
    needed={r['file_name']:r for r in rows}; found={}
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            name=Path(member.filename).name
            if member.is_dir() or name not in needed:continue
            assert name not in found,('duplicate image member',name)
            r=needed[name];b=z.read(member);im=Image.open(io.BytesIO(b)).convert('RGB')
            assert list(im.size)==r['expected_size'],(name,im.size,r['expected_size'])
            found[name]=(dict(r,original_sha256=hashlib.sha256(b).hexdigest(),source_rgb_sha256=R18.digest(im),archive_member=member.filename),im.crop(r['bbox']))
    assert set(found)==set(needed),('missing archive members',sorted(set(needed)-set(found))[:20])
    return [found[r['file_name']] for r in rows]

def prior_near(prior,archive):
    old=defaultdict(list)
    for r in prior['real']:old[str(r['source_id'])].append(r)
    seen=set();near=[];original=set();source_rgb=set()
    with tarfile.open(archive,'r|gz') as t:
        for m in t:
            sid=Path(m.name).stem
            if not m.isfile() or sid not in old or Path(m.name).suffix.lower() not in ('.jpg','.jpeg','.png'):continue
            assert sid not in seen;seen.add(sid);b=t.extractfile(m).read();h=hashlib.sha256(b).hexdigest();im=Image.open(io.BytesIO(b)).convert('RGB');original.add(h);source_rgb.add(R18.digest(im))
            for r in old[sid]:
                assert h==r['original_sha256'] and list(im.size)==r['expected_size']
                c=im.crop(r['bbox']);assert R18.digest(c)==r['rgb_sha256']
                near.append((R18.dhash(c),c.width/c.height,'prior:'+r['key']))
    assert seen==set(old) and len(near)==len(prior['real'])
    return near,original,source_rgb

def audit(rows,exact,near,original,source_rgb):
    audited=R18.audit_rows(rows,exact,near);by_original=defaultdict(list);by_rgb=defaultdict(list)
    for r,_ in audited:by_original[r['original_sha256']].append(r['group']);by_rgb[r['source_rgb_sha256']].append(r['group'])
    duplicates={g for dd in (by_original,by_rgb) for gs in dd.values() if len(gs)>1 for g in gs}
    out=[]
    for r,im in audited:
        hit=r['original_sha256'] in original or r['source_rgb_sha256'] in source_rgb or r['group'] in duplicates
        out.append((dict(r,source_exact_or_duplicate=hit,exclude_exact_group=bool(r['exclude_exact_group'] or hit)),im))
    return out
