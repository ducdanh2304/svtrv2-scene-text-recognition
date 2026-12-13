"""Locked P2A input validation and post-seal training-pilot scoring."""
import argparse, collections, hashlib, io, json, zipfile
from contextlib import contextmanager
from pathlib import Path
from PIL import Image
ZIP_SHA='2a6f22fc765cbf686edb5dc11e1ceab9755e0b56d71ec16bafda6cd851289d93'
MANIFEST_SHA='007f8ff1ea3c21a6f16795933287a577d0784895de68096597a993795864b69d'
LABEL_SHA='41af88371a794631769dfe7f825a9e16857fee6513ef7a612ce3cd125323040f'
def sha(b): return hashlib.sha256(b).hexdigest()
def fsha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()
def rows(b):return [json.loads(x) for x in b.splitlines() if x.strip()]
def emit(p,rs):
    with Path(p).open('x',encoding='utf-8') as f:
        for r in rs:f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
def dump(p,obj):Path(p).write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
def rgb(im):return sha(f'{im.width}x{im.height}:'.encode()+im.convert('RGB').tobytes())
@contextmanager
def open_p2a(src):
    src=Path(src)
    if src.is_file():
        assert fsha(src)==ZIP_SHA,'Wrong P2A archive bytes'
        with zipfile.ZipFile(src) as z:yield z
    else:
        assert src.is_dir(), 'P2A input not found'
        class Extracted:
            def read(self,name):
                assert name.startswith('output/')
                path=src/name[len('output/'):]
                assert path.resolve().is_relative_to(src.resolve()), 'Unsafe input path'
                return path.read_bytes()
        yield Extracted()

def prepare(src,dest):
    dest.mkdir(parents=True,exist_ok=False);(dest/'crops').mkdir()
    with open_p2a(src) as z:
        b=z.read('output/manifest.jsonl');assert sha(b)==MANIFEST_SHA
        m=rows(b);assert len(m)==len({r['key'] for r in m})==len({r['rgb_sha256'] for r in m})==1800
        groups=collections.defaultdict(set);out=[]
        for r in m:
            groups[r['partition']].add(r['group']);name=Path(r['file']);assert name.parent==Path('crops') and name.suffix=='.png'
            data=z.read('output/'+r['file']);im=Image.open(io.BytesIO(data)).convert('RGB');assert rgb(im)==r['rgb_sha256'] and list(im.size)==r['size']
            (dest/name).write_bytes(data)
            # Exclude min_steps (label-derived), annotations and all labels from inference input.
            out.append({k:r[k] for k in ('key','group','base_id','partition','bucket','view','file','size','rgb_sha256')})
        assert {k:len(v) for k,v in groups.items()}=={'train':750,'internal_val':150};assert not groups['train']&groups['internal_val']
        assert collections.Counter(r['partition'] for r in out)=={'train':1500,'internal_val':300}
    emit(dest/'blind_manifest.jsonl',out);dump(dest/'data_lock.json',{'p2a_expected_zip_sha256':ZIP_SHA,'p2a_zip_sha256':ZIP_SHA if src.is_file() else None,'input_kind':'zip' if src.is_file() else 'extracted','p2a_manifest_sha256':MANIFEST_SHA,'blind_manifest_sha256':fsha(dest/'blind_manifest.jsonl'),'n':len(out)})
    print('P2B_BLIND_INPUT_PASS',len(out),flush=True)
def load_blind(dest):
    lock=json.loads((dest/'data_lock.json').read_text());assert lock['p2a_expected_zip_sha256']==ZIP_SHA and lock['p2a_zip_sha256'] in (None,ZIP_SHA) and lock['p2a_manifest_sha256']==MANIFEST_SHA and lock['blind_manifest_sha256']==fsha(dest/'blind_manifest.jsonl')
    m=rows((dest/'blind_manifest.jsonl').read_bytes());assert len(m)==1800
    for r in m:
        im=Image.open(dest/r['file']).convert('RGB');assert rgb(im)==r['rgb_sha256'] and list(im.size)==r['size'];yield r,im

def score(src,out):
    from rapidfuzz.distance.Levenshtein import distance
    seal=json.loads((out/'blind_seal.json').read_text());assert seal and all(fsha(out/n)==h for n,h in seal.items());assert 'blind.jsonl' in seal
    b=rows((out/'blind.jsonl').read_bytes());assert len(b)==len({r['key'] for r in b})==1800
    with open_p2a(src) as z:
        lb=z.read('output/labels.jsonl');assert sha(lb)==LABEL_SHA
        labels={r['key']:r['gt'] for r in rows(lb)}
    assert set(labels)=={r['key'] for r in b};scored=[]
    for r in b:
        y=labels[r['key']];assert y
        n=r['native'];t=r['teacher'];pool=r['candidates'];native_pool=r['native_candidates']
        assert t in pool and n in native_pool
        scored.append({k:r[k] for k in ('key','source_group','partition','bucket','view','native','teacher','candidates','native_candidates','native_timesteps','nominations') }|{'gt':y,'teacher_oracle':y in pool,'native_oracle':y in native_pool,'native_error':distance(y,n),'teacher_error':distance(y,t),'teacher_negatives':list(dict.fromkeys(c for c in pool if c and c!=y)),'native_negatives':list(dict.fromkeys(c for c in native_pool if c and c!=y))})
    emit(out/'scored.jsonl',scored)
    def summary(rs):
        den=sum(len(r['gt']) for r in rs);n=len(rs)
        return {'n':n,'chars':den,'native_accuracy':sum(r['native_error']==0 for r in rs)/n,'teacher_accuracy':sum(r['teacher_error']==0 for r in rs)/n,'native_cer':sum(r['native_error'] for r in rs)/den,'teacher_cer':sum(r['teacher_error'] for r in rs)/den,'native_oracle':sum(r['native_oracle'] for r in rs)/n,'teacher_oracle':sum(r['teacher_oracle'] for r in rs)/n,'native_errors':sum(r['native_error'] for r in rs),'teacher_errors':sum(r['teacher_error'] for r in rs),'native_negative_covered':sum(bool(r['native_negatives']) for r in rs),'teacher_negative_covered':sum(bool(r['teacher_negatives']) for r in rs),'native_negative_count':sum(len(r['native_negatives']) for r in rs),'teacher_negative_count':sum(len(r['teacher_negatives']) for r in rs)}
    report={}
    for p in ('train','internal_val'):
        sub=[r for r in scored if r['partition']==p];report[p]=summary(sub)
        for b in sorted({r['bucket'] for r in sub}):
            for v in ('clean','blur_moderate'):report[f'{p}:{b}:{v}']=summary([r for r in sub if r['bucket']==b and r['view']==v])
    dump(out/'pilot_metrics.json',report);dump(out/'status.json',{'status':'P2B_TEACHER_CAPTURE_COMPLETE','n':len(scored),'blind_seal_sha256':fsha(out/'blind_seal.json'),'labels_sha256':LABEL_SHA,'scored_sha256':fsha(out/'scored.jsonl'),'metrics_sha256':fsha(out/'pilot_metrics.json'),'student_training':False});print('P2B_TEACHER_CAPTURE_COMPLETE',len(scored),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['prepare','score']);p.add_argument('--zip',type=Path,required=True);p.add_argument('--dest',type=Path,required=True);a=p.parse_args();(prepare if a.stage=='prepare' else score)(a.zip,a.dest)
