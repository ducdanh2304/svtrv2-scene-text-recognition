"""Execute the exact derived backend with instrumented fake recognizers.
This validates control flow and missing-evidence alignment, not neural parity."""
import sys, types, contextlib, time
from pathlib import Path
import numpy as np
from PIL import Image
from spatial_native import install_spatial, EXPECTED_DERIVED_SHA
from hashlib import sha256
from types import SimpleNamespace as NS
from collections import Counter
source=Path(__file__).with_name('derived_backend_fixture.py').read_text()
assert sha256(source.encode()).hexdigest()==EXPECTED_DERIVED_SHA
def exercise(multi,mode,patched=True,global_only=False,ablation=False):
    im=Image.new('RGB',(12,4))
    crops=[im.crop((0,0,7,4)),im.crop((5,0,12,4))] if multi else [im]
    spans=[(0,7),(5,12)] if multi else [(0,12)]
    q=np.ones((4,3)); calls=Counter()
    result={'safe_scope':'ab','original_svtrv2_full12':'ab'}
    cap={'spans':spans,'parts':crops,'base':[q]*len(crops),'extra':[],'extra_spans':[],'angle':0}
    rec={'r9':'ab','v4':'ab'}
    def count(name,ret):
        def f(*a,**kw):
            calls[name]+=1
            return ret
        return f
    def wp(im):
        calls['w_full' if im.size==(12,4) else 'w_crop']+=1
        return NS(text='ac')
    w=NS(predict=wp,score=count('w_score',{'scores':{}}))
    def s2(m,views,stats):
        calls['s2_views']+=len(views);return [q]*len(views)
    def r3(m,views,chars,stats):
        calls['r3_views']+=len(views);return [(NS(text='ac'),q,q,['ac'])]*len(views)
    def masses(c,*args):return -np.arange(len(c),dtype=float)
    def ar(c,w,im,observed):w.predict(im);w.score(c);return masses(c)
    def prob(x):
        if x is None:return None
        v=np.exp(x-np.max(x));return v/v.sum()
    def comb(v,w):
        assert len(v)==len(w)
        valid=[(x,y) for x,y in zip(v,w) if x is not None]
        return sum(x*y for x,y in valid)/sum(y for x,y in valid) if valid else None
    def avg(*x):
        ok=[v for v in x if v is not None];return np.mean(ok,axis=0) if ok else None
    mod={
      'longtext_final':NS(greedy_ctc=lambda *a:'ab',normalize_ltb=lambda s:s,stitch_v2=lambda *a:('abc',None)),
      'longtext_v3':NS(ctc_events=lambda *a:[],stitch_evidence=lambda *a,**kw:'abc'),
      'alex_ctc':NS(normalized_probs=lambda *a:q/3,reference_events=lambda *a:[]),
      'alex_e7':NS(mapped_events=lambda *a:[NS(x=2),NS(x=9)]),
      'alex_e5':NS(beam_events=lambda *a,**kw:[('ad',0,0)])
    }
    saved={k:sys.modules.get(k) for k in mod};sys.modules.update(mod)
    env=dict(GlobalEfficientR15=object,np=np,perf_counter=time.perf_counter,_TRACE_LOCK=contextlib.nullcontext(),
       capture_r9=count("native_scope",(result,cap,rec)),same_view=lambda c,im,crop,sp:crop.size==im.size,
       batch_s2=s2,batch_r3=r3,choose_fuse=lambda r,w,d:r,mixture=lambda *a,**kw:('ab',0,0),
       norm=lambda s:s,spatial_decode=lambda *a:('abd',None),raw_masses=masses,ar_masses=ar,prob=prob,
       coverage_weights=lambda spans,coords:[1/len(spans)]*len(spans),project=lambda ref,s,coords,sp:s,
       combine_views=lambda v,w:prob(comb(v,w)),d5_combine=comb,d5_safe=lambda v:None if v is None else list(v),
       average=avg,choose=lambda c,t:(c[0],c[0],None))
    try:
        exec(compile(source,'original','exec'),env)
        C=env['GlobalCaptureD5']
        if patched:
            derived=install_spatial(C,source)
            if ablation:
                from ablation_backend import install
                install(C,derived)
        m=C();m.torch=NS(inference_mode=contextlib.nullcontext);m.scope=NS(device='cpu',scope=NS(predict_image=count('s2_scope',{'safe_scope':'ab'})),recognizer=NS(base=NS(_forward_grouped=lambda *a,**kw:[q])))
        m.motion=NS(predict=count('motion',NS(text='ab')));m.r9_model={};m.s2rec=None;m.vision_stats={};m.r3=None;m.chars='abc';m.w=w;m.delta=0;m.spatial_mode=mode;m.ablate_global_only=global_only
        row=m._batch_evidence(im);row.pop('latency_ms')
        assert all(len(v)==len(m.d5_trace['view_weights']) for v in m.d5_trace['view_masses'])
        return row,m.d5_trace,calls,getattr(m,'spatial_audit',None)
    finally:
        for k,v in saved.items():
            if v is None:sys.modules.pop(k,None)
            else:sys.modules[k]=v
for multi in (False,True):
    base=exercise(multi,'baseline',False)
    assert base[:3]==exercise(multi,'baseline')[:3]
    for mode in ('native_spatial','native_spatial_lite'):
        res=exercise(multi,mode)
        if not multi:
            assert base[:3]==res[:3]
        else:
            row,trace,calls,audit=res
            assert calls['s2_views']==calls['r3_views']==1 and calls['w_crop']==0
            assert calls['s2_scope']==int(mode=='native_spatial')
            assert trace['raw_spatial'][0] is not None and trace['raw_spatial'][1:]==[None]*3
            assert all(all(v is None for v in arr) for arr in trace['view_masses'][1:])
            assert all(v is not None for v in trace['raw_full'])
            assert 'ab' in row['candidates'] and audit['intervened']
print('SPATIAL_NATIVE_BACKEND_FIXTURE_PASS')

for multi in (False,True):
    for mode in ('native_spatial','baseline'):
        a=exercise(multi,mode)
        b=exercise(multi,mode,ablation=True)
        assert a[:3]==b[:3], 'nonintervened parity'
    row,trace,calls,audit=exercise(multi,'native_spatial',global_only=True,ablation=True)
    assert calls['native_scope']==calls['s2_scope']==calls['w_crop']==0
    assert calls['s2_views']==calls['r3_views']==1
    assert trace['raw_spatial']==[None]*4 and trace['spatial_table']==[None]*4
    assert trace['view_weights']==[] and all(not a for a in trace['view_masses'])
    assert row['pred']['scope'] is None and row['pred']['scope_s2'] is None
    assert row['r15_r9']['r9'] is None and None not in row['candidates']
    assert not row['spatial_used'] and audit['global_only'] and not audit['s2_scope_executed']
print('ABLATION_BACKEND_CONTROL_FLOW_PASS')
