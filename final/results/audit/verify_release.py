"""Audit completed A123 archive and export report tables. CPU only; does not run inference."""
import csv, hashlib, json, math, sys, zipfile
from pathlib import Path
import numpy as np

def sha(b): return hashlib.sha256(b).hexdigest()
def lev(a,b):
    if len(a)<len(b): a,b=b,a
    d=list(range(len(b)+1))
    for i,c in enumerate(a,1):
        e=[i]
        for j,t in enumerate(b,1):
            e.append(min(d[j]+1,e[-1]+1,d[j-1]+(c!=t)))
        d=e
    return d[-1]

def audit(archive,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        assert len(z.namelist())==len(set(z.namelist()))
        def get(n): return json.loads(z.read(n))
        def rows(n): return [json.loads(l) for l in z.read(n).splitlines()]
        h=get('SHA256.json')
        assert set(h)==set(z.namelist())-{'SHA256.json'}
        assert all(sha(z.read(k))==v for k,v in h.items())
        status=get('status.json'); assert status['status']=='ADAPTER_ABLATION_COMPLETE'
        lock=get('run_lock.json'); dl=get('data/data_lock.json')
        assert dl==lock['data_lock']
        assert all(sha(z.read('data/'+k))==v for k,v in dl['files'].items())
        assert get('blind_seal.json')['paired.jsonl']==sha(z.read('paired.jsonl'))
        for key,name in {'runner_sha256':'run_adapter_ablation.py','adapter_integration_sha256':'adapter_integration.py','final_policy_sha256':'final_candidate_policy.json','worker_patched_sha256':'worker_patched.py','ablation_backend_sha256':'ablation_backend.py','ablation_infer_sha256':'ablation_infer.py','fit_source_sha256':'fit_spatial.py','capture_sha256':'capture_details.py'}.items():
            assert sha(z.read('source/'+name))==lock[key],name
        aa=get('adapter_audit.json')
        assert aa['adapter_parameters']==79648 and aa['raw_ctc_parity'] and aa['raw_ctc_hook_counts']==[2,2,2]
        assert set(aa['checkpoints'])=={'b0_rctc_state.pt','adapter_a123_state.pt','s2_aug_state.pt'}
        paths={'real_image_raw_ctc_parity','full_image_prediction','raw_ctc_microbatch','spatial_recognizer'}
        assert set(x['path'] for x in aa['live_paths'])==paths
        assert all(len(x['hook_counts'])==3 and min(x['hook_counts'])>0 and len(set(x['hook_counts']))==1 for x in aa['live_paths'])
        assert get('early_v2_parity.json')['passed']
        rr=rows('paired.jsonl'); lab=rows('data/labels.jsonl'); manifest=rows('data/manifest.jsonl')
        labels={r['key']:r['gt'] for r in lab}; mm={r['key']:r for r in manifest}
        assert len(rr)==len(lab)==len(manifest)==len(labels)==len(mm)==len({r['key'] for r in rr})==dl['n']==710
        assert set(labels)==set(mm)=={r['key'] for r in rr}
        assert len({r['group'] for r in rr})==dl['groups']==355
        methods=['native','s2_aug_final','final','symmetric_single','global_only','no_verifier','exact_only','pairwise_edit','mbr']
        assert all(set(r['results'])==set(methods) for r in rr)
        for r in rr:
            v=r['results']; m=mm[r['key']]
            assert (r['group'],r['bucket'],r['view'])==(m['group'],m['bucket'],m['view'])
            assert all(v[k]['motion_variant']=='a123' for k in ('final','symmetric_single','global_only'))
            assert v['s2_aug_final']['motion_variant']=='s2_aug'
            assert all(v[k]['feature_shape'][1]==118 and not v[k]['r3_tta'] and v[k]['nominations']['b0']==v['native']['text'] for k in ('final','s2_aug_final','symmetric_single','global_only'))
            assert v['global_only']['spatial_audit']['global_only'] and not v['global_only']['spatial_audit']['s2_scope_executed']
            assert v['no_verifier']['text']==v['final']['pred']['baseline'] and v['no_verifier']['ms']==v['final']['anchor_ms']
            assert all(v[k]['candidates']==v['final']['candidates'] for k in ('no_verifier','exact_only','pairwise_edit','mbr'))
        ref=get('source/v2_reference.json'); observed={}
        for r in rr:
            k=r['key'];v=r['results']['s2_aug_final'];f=ref['rows'][k]
            pool=sha(json.dumps(v['candidates'],ensure_ascii=False,separators=(',',':')).encode())
            assert (v['text'],pool[:24],v['feature_hash'][:24])==(f['text'],f['pool_sha'],f['feature_hash'])
            observed[k]={'pool_sha':pool,'feature_hash':v['feature_hash']}
        assert set(observed)==set(ref['rows'])
        for field,refname in [('pool_sha','full_pool_digest'),('feature_hash','full_feature_digest')]:
            assert sha(json.dumps([(k,observed[k][field]) for k in sorted(observed)],ensure_ascii=False,separators=(',',':')).encode())==ref[refname]
        gt=[labels[r['key']] for r in rr]; lens=np.array([len(g) for g in gt]); assert min(lens)>0
        err={m:np.array([lev(r['results'][m]['text'],g) for r,g in zip(rr,gt)]) for m in methods}
        times={m:np.array([r['results'][m]['ms'] for r in rr]) for m in methods if 'ms' in rr[0]['results'][m]}
        assert all(np.all(np.isfinite(t)&(t>0)) for t in times.values())
        ev=get('evaluation.json')
        def metrics(ix,m):
            e=err[m][ix];d=dict(n=len(ix),correct=int(sum(e==0)),errors=int(sum(e)),characters=int(sum(lens[ix])),accuracy_pct=float(100*np.mean(e==0)),cer_pct=float(100*sum(e)/sum(lens[ix])))
            if m in times: d.update(mean_ms=float(np.mean(times[m][ix])),p95_ms=float(np.percentile(times[m][ix],95)))
            if 'candidates' in rr[0]['results'][m]:
                c=[rr[i]['results'][m]['candidates'] for i in ix]
                d.update(oracle_pct=float(100*np.mean([gt[i] in cc for i,cc in zip(ix,c)])),mean_candidates=float(np.mean([len(cc) for cc in c])))
            return d
        def check(d,e):
            for k,v in d.items():
                assert np.allclose(v,e[k],rtol=1e-10,atol=1e-10),(k,v,e[k])
        allix=np.arange(len(rr))
        groups={'overall':allix}
        for b in sorted({r['bucket'] for r in rr}):
            groups[b]=np.array([i for i,r in enumerate(rr) if r['bucket']==b])
            for view in sorted({r['view'] for r in rr}):
                groups[b+':'+view]=np.array([i for i,r in enumerate(rr) if r['bucket']==b and r['view']==view])
        groups['long_all']=np.array([i for i,r in enumerate(rr) if r['bucket'].startswith('long_')])
        for name,ix in groups.items():
            e=ev['overall'] if name=='overall' else ev['strata'][name]
            for m in methods: check(metrics(ix,m),e['results'][m])
            if name not in ('overall','long_all'): continue
            gs=sorted({rr[i]['group'] for i in ix}); ids=np.array([gs.index(rr[i]['group']) for i in ix])
            draw=np.random.default_rng(40607).integers(0,len(gs),(10000,len(gs)))
            def agg(v): return np.bincount(ids,weights=v,minlength=len(gs))[draw].sum(1)
            den=agg(np.ones(len(ix))); chars=agg(lens[ix])
            for m in methods:
                if m=='final':continue
                delta=(err['final'][ix]==0).astype(int)-(err[m][ix]==0).astype(int)
                ed=err['final'][ix]-err[m][ix]
                d=dict(delta_accuracy_pp=float(100*delta.mean()),delta_cer_pp=float(100*ed.sum()/lens[ix].sum()),rescue=int(sum(delta==1)),regression=int(sum(delta==-1)),accuracy_ci_pp=np.percentile(100*agg(delta)/den,[2.5,97.5]),cer_ci_pp=np.percentile(100*agg(ed)/chars,[2.5,97.5]))
                if m in times:
                    d.update(speedup_control_over_final=times[m][ix].mean()/times['final'][ix].mean(),delta_mean_ms=times['final'][ix].mean()-times[m][ix].mean(),speedup_ci=np.percentile(agg(times[m][ix])/agg(times['final'][ix]),[2.5,97.5]))
                check(d,e['final_minus_control'][m])
        for view in ['clean','blur_moderate']:
            groups[view]=np.array([i for i,r in enumerate(rr) if r['view']==view])
        groups['hiertext']=np.array([i for i,r in enumerate(rr) if mm[r['key']]['source']=='hiertext_test'])
        groups['wordart']=groups['artistic']
        table=[dict(cohort=g,method=m,**metrics(ix,m)) for g,ix in groups.items() for m in methods]
        fields=list(dict.fromkeys(k for r in table for k in r))
        with (out/'metrics_all.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(table)
        contrasts=[dict(control=k,**v) for k,v in ev['overall']['final_minus_control'].items()]
        with (out/'paired_contrasts.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in contrasts for k in r)));w.writeheader();w.writerows(contrasts)
        audit=dict(status='CPU_RELEASE_AUDIT_PASS',archive=Path(archive).name,archive_sha256=sha(Path(archive).read_bytes()),hash_entries=len(h),n=len(rr),groups=len({r['group'] for r in rr}),characters=int(lens.sum()),methods=methods,bootstrap_draws=10000,coverage_complete=dl['coverage_complete'],coverage=dl['accepted_counts'],gpu=lock['gpu'],notes=['Archive/source/metric checks performed on recorded run, not new GPU inference.','No independent test or full official benchmark claim.','Frozen verifier/calibration, no refit.','No-verifier time nested; untimed same-pool methods have no latency.','Both motion models resident; not standalone deployment memory.'])
        (out/'audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
        (out/'metrics_all.json').write_text(json.dumps(table,indent=2),encoding='utf-8')
        print(json.dumps(audit,indent=2));return audit

if __name__=='__main__': audit(sys.argv[1],sys.argv[2])
