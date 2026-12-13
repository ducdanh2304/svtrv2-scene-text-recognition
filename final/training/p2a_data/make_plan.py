import collections,gzip,hashlib,io,json,math,re,zipfile
from pathlib import Path
ROOT=Path('/mnt/data'); OUT=ROOT/'cs406_p2_build'; SEED='CS406-STUDENT-P2-PILOT-v1:'
def sha(x):return hashlib.sha256(x).hexdigest()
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
ref_crop=set();ref_source=set();refs=[]
with zipfile.ZipFile(ROOT/'cs406_sources/CS406_FINAL_RESEARCH_PACKAGE.zip') as z:
    with zipfile.ZipFile(io.BytesIO(z.read('evidence/holdouts/CS406_FINAL3D_LOCKED_DATA.zip'))) as y:
        r=json.loads(y.read('registry.json'));ref_crop.update(r['crop_hashes']);ref_source.update(r['source_hashes']); refs.extend(json.loads(l) for l in y.open('manifest.jsonl'))
with zipfile.ZipFile(ROOT/'cs406_sources/CS406_ADAPTIVE_FINAL_20261205T090559Z.zip') as z:
    for n in ['dev_manifest.jsonl','test_manifest.jsonl']:refs.extend(json.loads(l) for l in z.open(n))
for r in refs:
    if r.get('rgb_sha256'):ref_crop.add(r['rgb_sha256'])
    for k in ['original_sha256','source_rgb_sha256']:
        if r.get(k):ref_source.add(r[k])
with zipfile.ZipFile(ROOT/'CS406_STUDENT_P1_20261205T162317Z.zip') as z:
    excluded=set(json.loads(z.read('student_p1/known_hiertext_groups.json')))
    excluded.update(r['group'].split(':')[1] for r in refs if r['group'].startswith('hiertext:'))
    # Source-id overlap is checked on the exact original annotation bytes (verified independently).
    pool=collections.defaultdict(list); ids=set(); counts=collections.Counter(); conflicts=[]
    with gzip.GzipFile(fileobj=z.open('student_p1/hiertext_train.source')) as gz:
      for im in docs(io.TextIOWrapper(gz,encoding='utf-8')):
        sid=im['image_id'];assert sid not in ids;ids.add(sid)
        if sid in excluded:conflicts.append(sid);continue
        sz=[im['image_width'],im['image_height']]; by=collections.defaultdict(list)
        for pi,p in enumerate(im['paragraphs']):
          for li,line in enumerate(p['lines']):
            for co,lo,hi in [('long_26_55',26,55),('long_56_100',56,100)]:
                a=eligible(line,lo,hi,sz)
                if a:by[co].append(dict(a,id=f'hiertext:{sid}:line:{pi}:{li}',group='hiertext:'+sid,source_id=sid,source='hiertext_train',bucket=co,expected_size=sz))
            for wi,w in enumerate(line.get('words',[])):
                a=eligible(w,3,15,sz)
                if a:by['word'].append(dict(a,id=f'hiertext:{sid}:word:{pi}:{li}:{wi}',group='hiertext:'+sid,source_id=sid,source='hiertext_train',bucket='word',expected_size=sz))
        for co,v in by.items():pool[co].append(choose(v));counts[co]+=len(v)
    assert len(ids)==8281
    assert not conflicts,conflicts
    art=z.read('student_p1/wordart15_train.source').decode('utf-8-sig')
    for l in art.splitlines():
        if not l.strip():continue
        fn,raw=l.split(maxsplit=1);gt=norm(raw)
        if not re.fullmatch(r'[\x20-\x7e]+',raw) or not 3<=len(gt)<=100 or min_steps(gt)>256:continue
        basename=Path(fn).name
        pool['artistic'].append(dict(id='wordart15:train:'+basename,group='wordart15:train:'+basename,source_id=basename,source='wordart15_train',bucket='artistic',archive_path=fn,gt_raw=raw,gt=gt,min_steps=min_steps(gt)))
    plan=[];used=set(); quotas={'long_56_100':(84,16),'long_26_55':(166,34),'word':(250,50),'artistic':(250,50)}
    for co,(nt,nv) in quotas.items():
        selected=[x for x in sorted(pool[co],key=lambda x:rank('select:'+x['id'])) if x['group'] not in used][:nt+nv]
        assert len(selected)==nt+nv
        for i,x in enumerate(sorted(selected,key=lambda x:rank('partition:'+x['group']))):
            assert x['group'] not in used;used.add(x['group']);x['partition']='train' if i<nt else 'internal_val';plan.append(x)
    assert len(plan)==len(used)==900
    # Source IDs, not predictions or validation performance, determine selection and split.
    (OUT/'plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2))
    (OUT/'reference_hashes.json').write_text(json.dumps({'crop':sorted(ref_crop),'source':sorted(ref_source),'note':'Exact RGB and source hash references from FINAL3D registry + Adaptive dev/test manifests; incomplete upstream/near-duplicate coverage.'}))
    summary={'status':'ANNOTATION_PLAN_ONLY','seed':SEED,'source_images_scanned':len(ids),'known_hiertext_id_overlap':len(conflicts),'historical_group_exclusions':len(excluded),'eligible_scene_counts':{k:len(v) for k,v in pool.items()},'eligible_region_counts':dict(counts),'planned':dict(collections.Counter(x['partition']+':'+x['bucket'] for x in plan)),'reference_crop_hashes':len(ref_crop),'reference_source_hashes':len(ref_source),'plan_sha256':sha((OUT/'plan.json').read_bytes()),'reference_sha256':sha((OUT/'reference_hashes.json').read_bytes())}
    (OUT/'plan_summary.json').write_text(json.dumps(summary,indent=2));print(json.dumps(summary,indent=2))
