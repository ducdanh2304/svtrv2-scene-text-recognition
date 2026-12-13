"""Rebuild exactly the V2 pixel cohort from official archives, verify all locks."""
import argparse,json,hashlib,shutil
from pathlib import Path
from final_data import acquire,get_refs,hier_rows,art_rows,file_sha

def main():
    p=argparse.ArgumentParser()
    for k in ('p2a','hier-gt','art-gt','hier-archive','art-archive','out'):
        p.add_argument('--'+k,required=True,type=Path)
    a=p.parse_args();src=Path(__file__).resolve().parent
    lock=json.loads((src/'v2_data_lock.json').read_text())
    assert lock['n']==710 and lock['groups']==355
    for f,n in zip((a.hier_gt,a.art_gt,a.hier_archive,a.art_archive),('hiertext_test.jsonl.gz','wordart_testA_labels.txt','hiertext_test.tgz','wordart_testA.zip')):
        assert file_sha(f)=={Path(k).name:v for k,v in lock['downloads'].items()}[n],f
    plan_path=src/'v2_plan.json';assert file_sha(plan_path)==lock['files']['plan.json']
    plan=json.loads(plan_path.read_text());assert len(plan)==355
    ref,h,art=get_refs(a.p2a)
    assert all((r['source_id'] not in h if r['source']=='hiertext_test' else r['source_id'] not in art) for r in plan)
    assert not a.out.exists();a.out.mkdir(parents=True)
    shutil.copy2(plan_path,a.out/'plan.json')
    rep=acquire(plan,ref,a.out,hier_rows(a.hier_archive,plan),art_rows(a.art_archive,plan))
    assert rep['issues']==0 and rep['observations']==710
    manifest=[json.loads(l) for l in (a.out/'manifest.jsonl').read_text().splitlines()]
    blind=[{k:r[k] for k in ('key','group','bucket','view','file','size','rgb_sha256')} for r in manifest]
    with (a.out/'blind_manifest.jsonl').open('x') as f:
        for r in blind:f.write(json.dumps(r)+'\n')
    # Retain the reserve-screen audit from V2, rather than rerunning sample selection.
    shutil.copy2(src/'v2_reserve_screen.json',a.out/'reserve_screen.json')
    for n,v in lock['files'].items():assert file_sha(a.out/n)==v,('V2 cohort mismatch',n)
    shutil.copy2(src/'v2_data_lock.json',a.out/'data_lock.json')
    print('V2_EXACT_COHORT_RECONSTRUCTED',len(blind),len({r['group'] for r in blind}),flush=True)
if __name__=='__main__':main()
