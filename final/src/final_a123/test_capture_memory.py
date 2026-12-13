import tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from capture_details import capture_details,sha
from evidence_r9 import project_scores
q=np.log(np.full((4,37),1/37,dtype=np.float64))
vs=[(0.,2.,'a',q),(0.,2.,'b',q)]
R6=SimpleNamespace(E={'a':1,'b':2},project=lambda ref,y,xs,lo,hi:[1.]*len(y),ctc=lambda q,y:-float(len(y)+1))
def features(base,ref,xs,vs,pool):
    rows=project_scores(ref,xs,vs,pool,R6)
    def score(y):return float(np.mean([v['log_ctc'] for v in rows[y]['views']]))
    return [dict(y=y,candidate_mean_ctc=score(y),mean_group_delta=score(y)-score(base)) for y in pool]
R7=SimpleNamespace(pool_from_views=lambda *a:['a','b'],features=features,RICH=['candidate_mean_ctc','mean_group_delta'])
R8=SimpleNamespace(select=lambda *a:'a')
cap={'cross':[('a',None,[dict(span=[a,b],group=g,logq=q) for a,b,g,q in vs])],'xs':[1.]}
rec={'status':'live_replay','v4':'a','r9':'a','finite_n':2}
args=(cap,rec,['a','b','ab'],R7,R8,R6,{})
with tempfile.TemporaryDirectory() as d:
    p=Path(d);(p/'logq').mkdir()
    a=capture_details(*args,p,0)
    assert sha(p/a['raw_file'])==a['raw_sha256']
    with np.load(p/a['raw_file']) as z:assert np.array_equal(z['v0'],q)
    before=set(p.rglob('*'))
    b=capture_details(*args,None,0)
    assert set(p.rglob('*'))==before
    assert b['raw_file'] is None and b['raw_sha256'] is None
    assert {k:v for k,v in a.items() if k not in ('raw_file','raw_sha256')}=={k:v for k,v in b.items() if k not in ('raw_file','raw_sha256')}
    assert capture_details(cap,{'status':'skipped'},[],R7,R8,R6,{},None,0)=={'available':False,'status':'skipped'}
print('CAPTURE_MEMORY_DISK_PARITY_PASS')
