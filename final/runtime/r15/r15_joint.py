"""R15: live R9 nomination and factorial acquisition pilot. No fitting or GT at inference."""
from __future__ import annotations
import argparse, contextlib, csv, hashlib, json, math, sys, time, itertools, traceback
from pathlib import Path
import numpy as np
from rapidfuzz.distance import Levenshtein as Lev
import r7_core as R7
import r8 as R8


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def norm(s):return ''.join(c for c in str(s).casefold() if c in '0123456789abcdefghijklmnopqrstuvwxyz')
def jsonout(p,x):
    p=Path(p);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False));tmp.replace(p)
def jsonl(p,rows):
    with Path(p).open('w',encoding='utf-8') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
def csvout(p,rows):
    if not rows:return
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with Path(p).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def lse(x):
    a=np.asarray(x,dtype=np.float64);return float(np.logaddexp.reduce(a)) if a.size else -math.inf
def probs(x):
    a=np.asarray(x,dtype=np.float64);d=lse(a);return np.exp(a-d) if np.isfinite(d) else None
def raw_variants(s):return tuple(dict.fromkeys((s,s.upper(),s.title())))
def raw_masses(candidates,z,chars):
    # Fixed canonical spellings, arithmetic mean over unique variants. Composite, not a normalized class likelihood.
    from str_e2e.backends import global_probability as G
    return np.array([lse([G.raw_ctc_logprob(z,v,chars) for v in raw_variants(c)])-math.log(len(raw_variants(c))) for c in candidates])
def avg_views(xs):
    valid=[x for x in xs if x is not None];return np.stack(valid).mean(0) if valid else None
def safe_array(x):return None if x is None else [float(v) if np.isfinite(v) else None for v in x]
def decide(candidates,tables,base):
    q=avg_views([t for t in tables if t is not None]);assert q is not None and len(q)==len(candidates) and np.isclose(q.sum(),1.)
    j=max(range(len(candidates)),key=lambda i:(float(q[i]),candidates[i]==base,-i))
    return candidates[j],q

@contextlib.contextmanager
def tap_cross():
    import scope_e7_fast as F
    from str_e2e.backends.joint import _TRACE_LOCK
    cap={'cross':[],'xs':None};original_make,original_solve=F._make_view,F._solve
    def make(raw,span,group,scale,chars,ref_events):
        xs=[float(e.x) for e in ref_events]
        if cap['xs'] is not None and xs!=cap['xs']:raise RuntimeError('R9 reference coordinates changed within capture')
        cap['xs']=xs
        return original_make(raw,span,group,scale,chars,ref_events)
    def solve(scope,reference,ps,witnesses,views,nb,bf_cache):
        answer=original_solve(scope,reference,ps,witnesses,views,nb,bf_cache)
        if scope=='cross':cap['cross'].append((reference,list(ps),list(views)))
        return answer
    with _TRACE_LOCK:
        F._make_view,F._solve=make,solve
        try:yield cap
        finally:F._make_view,F._solve=original_make,original_solve

def r9_select(result,cap,model):
    b=result['safe_scope'];route=result['route'];rec={'v4':b,'r9':b,'route':route,'status':'route_fallback','finite_n':0}
    if route not in ('dense','v3') or not cap['cross']:return rec
    assert len(cap['cross'])==1
    ref,ps,views=cap['cross'][0];xs=cap['xs'];assert xs is not None and len(xs)==len(ref)
    vs=[(*v['span'],v['group'],v['logq']) for v in views]
    assert all(q.ndim==2 and q.shape[1]==37 and np.isfinite(q).all() and np.allclose(np.exp(q).sum(1),1,atol=1e-6) for a,b1,g,q in vs)
    pool=R7.pool_from_views(b,ref,ps,vs)
    if pool is None:rec['status']='pool_fallback';return rec
    f=R7.features(b,ref,xs,vs,pool)
    if f is None:rec['status']='nonfinite_base_fallback';return rec
    rec.update(r9=R8.select(dict(v4=b,features=f),model),status='live_replay',finite_n=len(f))
    assert rec['r9'] in {x['y'] for x in f}|{b}
    return rec

def capture_r9(scope,rec,im,model):
    from str_e2e.backends.joint import capture_scope
    with tap_cross() as captured:result,geometry=capture_scope(scope,rec,im)
    r9=r9_select(result,captured,model)
    return result,geometry,r9

def capture_art(model,im):
    # Same actual TTA invocation and classifier hook as archived global_joint. Keep every view, not only winner.
    import longtext_final as LT
    r=model.r3;d=r.model.decoder;head=d if hasattr(d,'w_atten_block') else d.ctc_decoder
    orig=r._predict_one;seen=[];views=[]
    def tapped(img,ratio_override=None):
        n=len(seen);s,c=orig(img,ratio_override)
        assert len(seen)==n+1
        z=seen[-1][0];assert z.ndim==2 and z.shape[1]==len(model.chars) and np.isfinite(z).all()
        assert norm(LT.greedy_ctc(z,model.chars))==norm(s)
        views.append((z,s,float(c)));return s,c
    hook=head.fc.register_forward_hook(lambda m,a,o:seen.append(o.detach().float().cpu().numpy()))
    r._predict_one=tapped
    try:p=r.predict(im)
    finally:r._predict_one=orig;hook.remove()
    assert views and p.text==max(views,key=lambda v:v[2])[1]
    wp=model.w.predict(im)
    return views,wp.text

def spatial_native(candidates,reference,cap,chars):
    # Use exactly the old SCOPE geometry and overlap coverage weights. This is a composite score.
    from str_e2e.backends import global_probability as G
    import alex_e7 as E7,alex_ctc as AX
    ref=norm(reference)
    if not ref:return None,None
    spans=cap['spans'];events=E7.mapped_events(ref,AX.reference_events(cap['base'],spans,chars))
    if not events or len(events)!=len(ref):return None,None
    coords=[float(e.x) for e in events];weights=G.coverage_weights(spans,coords);tables=[]
    for z,sp in zip(cap['base'],spans):
        local=candidates if len(spans)==1 else [G.project(ref,s,coords,sp) for s in candidates]
        obs=[z]+[q for q,ssp in zip(cap['extra'],cap['extra_spans']) if tuple(ssp)==tuple(sp)]
        masses=np.stack([raw_masses(local,q,chars) for q in obs]);tables.append(np.logaddexp.reduce(masses,axis=0)-math.log(len(obs)))
    val=G.combine_views(tables,weights)
    return val,[safe_array(x) for x in tables]

BITS={'native':(False,False,False),'blur':(True,False,False),'art':(False,True,False),'long':(False,False,True),'blur_art':(True,True,False),'blur_long':(True,False,True),'art_long':(False,True,True),'all':(True,True,True),'all_v4':(True,True,True)}

def compact(model,im,arm,r9model):
    import longtext_final as LT
    from str_e2e.backends.joint import capture_scope
    from str_e2e.backends import global_probability as G
    from str_e2e.backends.efficient_ctc import scoring_context
    B,A,L=BITS[arm];t=time.perf_counter();details={};obs={};cap=None;ref=None
    # Independent execution for each arm: do not generate or score with disabled experts.
    model.w.efficient_mode='e2';model.w.efficient_scored=0
    if A:model.w.begin_e2()
    try:
      with model.torch.inference_mode(),scoring_context(True):
        z0=model.scope.recognizer.base._forward_grouped([im],max_ratio=12)[0]
        native=norm(LT.greedy_ctc(z0,model.chars));obs['native']=[native]
        if L:
            t0=time.perf_counter()
            if arm=='all_v4':
                result,cap=capture_scope(model.scope.scope,model.scope.recognizer,im);r9={'v4':result['safe_scope'],'r9':result['safe_scope'],'route':result['route'],'status':'v4_control','finite_n':0}
            else:result,cap,r9=capture_r9(model.scope.scope,model.scope.recognizer,im,r9model)
            model.torch.cuda.synchronize();details['long_ms']=(time.perf_counter()-t0)*1000
            ref=r9['v4'];obs['long']=[norm(ref),norm(r9['r9'])];details['r9']=r9
        if B:
            z2=model.s2net(model.motion.pipe.preprocess(im))[0].detach().float().cpu().numpy()
            # Keep the original expert prediction, not only native CTC argmax under a different transform.
            motion=model.motion.predict(im).text;obs['blur']=[norm(motion),norm(LT.greedy_ctc(z2,model.chars))]
        if A:
            vs,wp=capture_art(model,im);obs['art']=[norm(s) for z,s,c in vs]+[norm(wp)]
        cand=list(dict.fromkeys(s for ss in obs.values() for s in ss));assert cand and native in cand
        native_raw=raw_masses(cand,z0,model.chars);nq=probs(native_raw);assert nq is not None
        tables={'native':nq};raw={'native':safe_array(native_raw)}
        if L:
            sq,sraw=spatial_native(cand,ref,cap,model.chars)
            if sq is not None:tables['native']=sq
            raw['native_spatial']=sraw;details['native_spatial_used']=sq is not None
        if B:
            br=raw_masses(cand,z2,model.chars);tables['blur']=probs(br);raw['blur']=safe_array(br)
        if A:
            ar_raw=[raw_masses(cand,z,model.chars) for z,s,c in vs];cq=avg_views([probs(x) for x in ar_raw]);raw['art_ctc']=[safe_array(x) for x in ar_raw]
            variants={s:raw_variants(s) for s in cand};res=model.w.score(sorted({v for vv in variants.values() for v in vv}));sc=res['scores']
            ar=None if sc is None else np.array([lse([sc[v] for v in variants[s] if sc.get(v) is not None])-math.log(len(variants[s])) for s in cand])
            aq=None if ar is None else probs(ar);raw['art_ar']=safe_array(ar);details['ar_reason']=res.get('reason');details['ar_available']=aq is not None
            tables['art']=avg_views([cq,aq])
        text,q=decide(cand,list(tables.values()),native)
    finally:
      if A:model.w.end_e2()
    model.torch.cuda.synchronize();elapsed=(time.perf_counter()-t)*1000
    return dict(text=text,ms=elapsed,candidates=cand,origins=obs,raw=raw,distributions={k:safe_array(v) for k,v in tables.items()},posterior=safe_array(q),details=details)


def spatial_first(ev):
    sel=[s if s is not None else f for f,s in zip(ev['full_table'],ev['spatial_table'])];return [sel[0],sel[1],avg_views([np.asarray(p,dtype=float) for p in sel[2:] if p is not None])]
def e4(model,im,cal):
    from str_e2e.backends.efficient_ctc import scoring_context
    from str_e2e.backends.global_probability import choose
    model.vision_mode='e4_batch';model.w.efficient_mode='e2';model.w.efficient_scored=0
    model.torch.cuda.synchronize();t=time.perf_counter();model.w.begin_e2()
    try:
        with scoring_context(True):
            ev=model.predict_evidence(im);text,_,q=choose(ev['candidates'],spatial_first(ev),cal['weights'],cal['temperatures'])
    finally:model.w.end_e2()
    model.torch.cuda.synchronize()
    return dict(text=text,ms=(time.perf_counter()-t)*1000,candidates=ev['candidates'],posterior=q,pred=ev['pred'],r9=ev.get('r15_r9'),crops=ev['crops'],spatial_used=ev['spatial_used'])

def digest(im):return hashlib.sha256(f'{im.width}x{im.height}:'.encode()+im.tobytes()).hexdigest()
def controlled(im):
    import cv2
    from PIL import Image
    k=max(3,2*int(round((.18*im.height-1)/2))+1)
    return Image.fromarray(cv2.filter2D(np.asarray(im),-1,np.ones((1,k),np.float32)/k,borderType=cv2.BORDER_REPLICATE))

def selftest():
    from types import SimpleNamespace
    a,b=decide(['a','b'],[np.array([.5,.5])],'b');assert a=='b' and np.allclose(b,[.5,.5])
    assert raw_variants('abc')==('abc','ABC','Abc') and len(raw_variants('123'))==1
    assert avg_views([None,np.array([1.,0.])]).tolist()==[1.,0.] and probs([-np.inf]) is None
    assert len({v for k,v in BITS.items() if k!='all_v4'})==8
    fallback=r9_select({'safe_scope':'abc','route':'orientation'},{'cross':[]},None);assert fallback['r9']=='abc'
    import r6_core as R6
    R6.tests()
    print('R15_CPU_TEST_PASS',flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path);p.add_argument('--selftest',action='store_true');a=p.parse_args()
    if a.selftest:selftest();return
    import torch,cv2,lmdb,yaml
    from str_e2e.system import STRSystem
    from str_e2e.backends.efficient_global import GlobalEfficient
    # Subclass of exact archived E4 with one added candidate and live R9 capture.
    from str_e2e.backends.efficient_global_r15 import GlobalEfficientR15
    sys.path.insert(0,str(Path.cwd()/'scripts'))
    from evaluate_unified_e2e_v1 import DATA,read_item
    o=a.out;spec=json.loads((o/'r15_manifest.json').read_text());cal=json.loads((o/'global_calibration.locked.json').read_text());r9=json.loads((o/'r8_model_lock.json').read_text())['models']['matched_contrast']
    cfg=yaml.safe_load(Path('configs/system.local.yaml').read_text());cfg['device']='cuda:0'
    torch.set_num_threads(2);cv2.setNumThreads(1);torch.backends.cudnn.benchmark=False
    # Instantiate once; two E4 paths share the exact same live backend objects.
    with STRSystem(cfg) as system:
        m=GlobalEfficient(system);injected=object.__new__(GlobalEfficientR15);injected.__dict__=m.__dict__.copy();injected.r9_model=r9
        methods=['ultimate','ultimate_r9']+list(BITS)
        blind=o/'r15_blind.jsonl';label_path=o/'r15_labels.jsonl';seen=set()
        # Journals are appended and flushed per image; historical prediction file is read only after sealing.
        if blind.exists():raise RuntimeError('Refuse to overwrite a prior journal')
        with blind.open('x',encoding='utf-8') as f,label_path.open('x',encoding='utf-8') as lf,contextlib.ExitStack() as stack:
            tx={name:stack.enter_context(stack.enter_context(lmdb.open(str(DATA[name][0]),readonly=True,lock=False,readahead=False)).begin()) for name in sorted({s['dataset'] for s in spec})}
            def image(s):
                im,gt=read_item(tx[s['dataset']],s['index']);assert digest(im)==s['rgb_sha256'],s
                return (controlled(im) if s['condition']=='controlled_blur' else im),gt
            # Warm every arm once (JIT and model cache startup excluded from reported timing).
            im,_=image(spec[0]);e4(m,im,cal);e4(injected,im,cal)
            for arm in BITS:compact(m,im,arm,r9)
            for i,s in enumerate(spec):
                im,gt=image(s);key=s['key'];assert key not in seen;seen.add(key);res={}
                # Rotate execution order to reduce systematic thermal/order bias; no result-dependent choice.
                order=methods[i%len(methods):]+methods[:i%len(methods)]
                for arm in order:
                    torch.cuda.synchronize()
                    res[arm]=e4(m,im,cal) if arm=='ultimate' else e4(injected,im,cal) if arm=='ultimate_r9' else compact(m,im,arm,r9)
                assert set(res)==set(methods) and all(norm(v['text']) in {norm(c) for c in v['candidates']} for v in res.values())
                r={'key':key,'dataset':s['dataset'],'index':s['index'],'condition':s['condition'],'source_group':s['source_group'],'rgb_sha256':digest(im),'results':res}
                f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n');f.flush()
                lf.write(json.dumps({'key':key,'gt':gt},ensure_ascii=False)+'\n');lf.flush()
                if (i+1)%10==0 or i+1==len(spec):print('R15_CAPTURE',i+1,len(spec),key,flush=True)
    jsonout(o/'r15_prediction_seal.json',{blind.name:sha(blind),label_path.name:sha(label_path),'r15_manifest.json':sha(o/'r15_manifest.json')})
    score(o)
    print('JOINT_R15_CAPTURE_COMPLETE',len(spec),flush=True)


def score(o):
    o=Path(o);seal=json.loads((o/'r15_prediction_seal.json').read_text());assert all(sha(o/n)==h for n,h in seal.items())
    rows=[json.loads(l) for l in (o/'r15_blind.jsonl').open()];labels={r['key']:norm(r['gt']) for r in map(json.loads,(o/'r15_labels.jsonl').open())};refs={r['key']:r for r in map(json.loads,(o/'r15_historical_reference.jsonl').open())};assert len(rows)==len(labels)==len({r['key'] for r in rows})
    scored=[];parity=[]
    for r in rows:
        key=r['key'];gt=labels[key];rr=r['results'];d={'key':key,'dataset':r['dataset'],'condition':r['condition'],'source_group':r['source_group'],'gt':gt};h=refs[key]
        for arm,v in rr.items():
            d[arm]=norm(v['text']);d[arm+'_ms']=v['ms'];d[arm+'_dist']=Lev.distance(d[arm],gt);d[arm+'_oracle']=int(gt in {norm(c) for c in v['candidates']});d[arm+'_n']=len(v['candidates'])
        direct=rr['long']['details']['r9'];d.update(v4=norm(direct['v4']),r9=norm(direct['r9']),r9_status=direct['status'],r9_ms=rr['long']['details']['long_ms'])
        for arm in ('v4','r9'):d[arm+'_dist']=Lev.distance(d[arm],gt)
        if r['condition']=='original':
            assert norm(h['gt'])==gt and h['rgb_sha256']==r['rgb_sha256'];p={'key':key,'dataset':r['dataset'],'ultimate_raw_equal':rr['ultimate']['text']==h['ultimate'],'ultimate_norm_equal':d['ultimate']==norm(h['ultimate']),'r9_injected_matches_direct':norm(rr['ultimate_r9']['r9']['r9'])==d['r9']}
            if 'r9' in h:p.update(r9_v4_equal=d['v4']==norm(h['v4']),r9_equal=d['r9']==norm(h['r9']),r9_route_equal=direct['route']==h['route'])
            parity.append(p)
        scored.append(d)
    csvout(o/'r15_scored.csv',scored);csvout(o/'r15_parity.csv',parity)
    groups={'all':scored}
    for r in scored:groups.setdefault(r['dataset']+'/'+r['condition'],[]).append(r)
    methods=list(rows[0]['results'])+['v4','r9'];metrics=[];paired=[];factorial=[]
    rng=np.random.default_rng(40615)
    for group,rs in groups.items():
        valid=[r for r in rs if r['gt']];den=sum(len(r['gt']) for r in valid);assert den
        for m in methods:
            errors=[r[m+'_dist'] for r in valid];base=[r['ultimate_dist'] for r in valid];ms=[r[m+'_ms'] for r in rs] if m not in ('v4','r9') else [r['r9_ms'] for r in rs] if m=='r9' else []
            gains=sum(a==0 and b>0 for a,b in zip(errors,base));harms=sum(a>0 and b==0 for a,b in zip(errors,base))
            rec=dict(group=group,method=m,n=len(valid),correct=sum(e==0 for e in errors),accuracy_pct=100*np.mean(np.array(errors)==0),cer_pct=100*sum(errors)/den,gains_vs_ultimate=gains,harms_vs_ultimate=harms,edit_errors=sum(errors),mean_ms=float(np.mean(ms)) if ms else None,p95_ms=float(np.percentile(ms,95)) if ms else None,oracle_pct=100*np.mean([r[m+'_oracle'] for r in valid]) if m not in ('v4','r9') else None)
            metrics.append(rec)
            if m!='ultimate':
                by={}
                for r in valid:
                    g=r['source_group'];old=by.get(g,(0,0,0));by[g]=(old[0]+int(r[m+'_dist']==0)-int(r['ultimate_dist']==0),old[1]+r[m+'_dist']-r['ultimate_dist'],old[2]+1)
                x=np.array(list(by.values()));sample=rng.integers(0,len(x),size=(2000,len(x)));v=x[sample].sum(1);ci=np.quantile(100*v[:,0]/v[:,2],[.025,.975]);paired.append(dict(group=group,method=m,groups=len(x),delta_pp=100*x[:,0].sum()/x[:,2].sum(),ci_lo=float(ci[0]),ci_hi=float(ci[1]),edit_delta=int(x[:,1].sum())))
        # True removal: full vs matching independent arms, including source candidate removal.
        for expert,arm in [('blur','art_long'),('art','blur_long'),('long','blur_art')]:
            factorial.append(dict(group=group,expert=expert,full='all',without=arm,delta_accuracy_pp=100*np.mean([int(r['all_dist']==0)-int(r[arm+'_dist']==0) for r in valid]),delta_ed=sum(r['all_dist']-r[arm+'_dist'] for r in valid),delta_mean_ms=float(np.mean([r['all_ms']-r[arm+'_ms'] for r in rs]))))
    csvout(o/'r15_metrics.csv',metrics);csvout(o/'r15_paired.csv',paired);csvout(o/'r15_expert_removal.csv',factorial)
    assert all(sha(o/n)==h for n,h in seal.items())
    jsonout(o/'r15_audit.json',{'n':len(rows),'label_valid':sum(bool(r['gt']) for r in scored),'prediction_seal':seal,'parity_original_n':len(parity),'ultimate_norm_parity':sum(r['ultimate_norm_equal'] for r in parity),'r9_injection_parity':sum(r['r9_injected_matches_direct'] for r in parity),'r9_original_ltb_n':sum('r9_equal'in r for r in parity),'r9_original_ltb_parity':sum(r.get('r9_equal',False) for r in parity),'limitations':['Historical exposed benchmark pilot; no model fitting and no independent natural degradation test.','E4 R9 injection reuses old calibration on changed candidate set; not refitted.','Compact is a new fixed equal-family pooling policy, not calibrated posterior; native spatial replaces native full where available.','Compact uses full-image S2 and Artistic only; E4 uses spatial specialists.','No adaptive acquisition learned; factorial static cost frontier.','R9 direct latency includes SCOPE capture, not native separate forward or compact scoring.','R9 standalone environment differs; parity reported, not assumed.','AR unavailable when EOS capacity exceeded; no fabricated score.']})

if __name__=='__main__':main()
