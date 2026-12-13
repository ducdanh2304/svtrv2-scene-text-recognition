import hashlib, itertools, json, math, zipfile, io, argparse
from pathlib import Path
import numpy as np
import pandas as pd
from rapidfuzz.distance import Levenshtein as Lev
ALPH='0123456789abcdefghijklmnopqrstuvwxyz'
def sha(b):return hashlib.sha256(b).hexdigest()
def runs(q,a,b):
    y=q.argmax(1);cuts=np.r_[0,np.flatnonzero(y[1:]!=y[:-1])+1,len(y)]
    return [(a+(l+r)/2/len(y)*(b-a),ALPH[y[l]-1]) for l,r in zip(cuts[:-1],cuts[1:]) if y[l]]
def advance(d,word,gt):
    for c in word:
        n=[d[0]+1]
        for j,g in enumerate(gt,1):n.append(min(d[j]+1,n[-1]+1,d[j-1]+(c!=g)))
        d=n
    return d
def oracle(cells,gt):
    d=list(range(len(gt)+1))
    for opts in cells:d=[min(x) for x in zip(*(advance(d,s,gt) for s in opts))]
    return d[-1]
def partition(vs,center):
    spans=sorted({(v[0],v[1]) for v in vs});edges={x for s in spans for x in s}
    if center:
        cs=sorted({(a+b)/2 for a,b in spans});edges.update((a+b)/2 for a,b in zip(cs[:-1],cs[1:]))
    cells=[];owner=[];edges=sorted(edges)
    for l,r in zip(edges[:-1],edges[1:]):
        valid=[v for v in vs if v[0]<=l and v[1]>=r]
        if not valid:return None,None
        def text(v):return ''.join(c for x,c in v[3] if l<=x<r)
        cells.append(sorted({text(v) for v in valid}));owner.append(text(min(valid,key=lambda v:(abs((v[0]+v[1])/2-(l+r)/2),(v[1]-v[0])/len(v[2]),v[0],v[1]))))
    return cells,''.join(owner)
def pool(vs):
    lo=min(v[0] for v in vs);hi=max(v[1] for v in vs);pitch=min((v[1]-v[0])/len(v[2]) for v in vs);n=math.ceil((hi-lo)/pitch);x=lo+(np.arange(n)+.5)*(hi-lo)/n
    groups={}
    for a,b,q,_ in vs:groups.setdefault((a,b),[]).append(q)
    total=np.zeros((n,37));count=np.zeros(n)
    for (a,b),qs in groups.items():
        mask=(x>=a)&(x<b)
        for q in qs:
            idx=np.minimum(len(q)-1,np.floor((x[mask]-a)/(b-a)*len(q)).astype(int));total[mask]+=np.exp(q[idx])/len(qs)
        count[mask]+=1
    if not np.all(count):return None
    return ''.join(c for _,c in runs(total/count[:,None],lo,hi))
def main():
    p=argparse.ArgumentParser();p.add_argument('--r4',required=True);p.add_argument('--r2',required=True);p.add_argument('--out',required=True);a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    for cells in [[['a',''],['b','aa']],[['ab','a'],['b',''],['c','cc']],[['']]]:
        for gt in ['','a','abc','aabc','cc']:assert oracle(cells,gt)==min(Lev.distance(''.join(x),gt) for x in itertools.product(*cells))
    z=zipfile.ZipFile(a.r4);r=zipfile.ZipFile(a.r2);assert z.testzip() is None and r.testzip() is None
    s=json.loads(z.read('r4_seal.json'));rs=json.loads(r.read('trace_seal.json'));lock=json.loads(z.read('r4_lock.json'))
    assert sha(z.read('r4_scores_no_labels.jsonl'))==s['journal_sha256'];assert sha(z.read('r4_lock.json'))==s['lock_sha256'];assert sha(r.read('trace_GT_blind.jsonl'))==rs['trace_sha256']==lock['r2_trace'];assert sha(r.read('trace_run_lock.json'))==rs['lock_sha256']==lock['r2_lock']
    J={x['id']:x for x in map(json.loads,z.read('r4_scores_no_labels.jsonl').splitlines())};assert set(J)==set(lock['ids']);assert len(J)==439
    blind=[];lats={};files=set(z.namelist());hashes={}
    for i,j in sorted(J.items()):
        b=j['v4'];rec=dict(id=i,v4=b,reference=j.get('reference') or b,route=j['route'],status='fallback',owner_center=b,owner_endpoints=b,pool=b)
        name=f'logits/{i}.npz'
        if j['route'] in ('dense','v3') and name in files:
            data=z.read(name);hashes[name]=sha(data);f=np.load(io.BytesIO(data),allow_pickle=False);meta=json.loads(str(f['meta']));assert str(f['reference'])==rec['reference'];vs=[]
            for k,v in enumerate(meta):
                q=f[f'q{k}'];aa,bb=v['span'];assert q.ndim==2 and q.shape[1]==37 and np.isfinite(q).all() and np.allclose(np.exp(q).sum(1),1,atol=1e-6) and aa<bb;vs.append((aa,bb,q,runs(q,aa,bb)))
            if vs:
                c,o=partition(vs,True);e,eo=partition(vs,False);po=pool(vs)
                if c is not None and e is not None and po is not None:
                    rec.update(status='decoded',owner_center=o,owner_endpoints=eo,pool=po,n_views=len(vs),n_cells=len(c));lats[i]={'center':c,'endpoints':e}
        blind.append(rec)
    pd.DataFrame(blind).to_csv(out/'predictions_blind.csv',index=False);(out/'lattices_blind.json').write_text(json.dumps(lats));(out/'cache_hashes.json').write_text(json.dumps(hashes,indent=2));seal={n:sha((out/n).read_bytes()) for n in ['predictions_blind.csv','lattices_blind.json']}
    S=pd.read_csv(r.open('research_predictions_scored.csv'),keep_default_na=False).set_index('id');C=pd.read_csv(z.open('cohort_images.csv')).set_index('id');assert set(C.index)==set(J);rows=[]
    for b in blind:
        i=b['id'];gt=S.at[i,'gt'];assert S.at[i,'v4']==b['v4'];ref=b['reference'];base=Lev.distance(b['v4'],gt);cand=[ref[:c['start']]+c['new']+ref[c['end']:] for c in J[i]['candidates']];eo=min([base,Lev.distance(ref,gt)]+[Lev.distance(t,gt) for t in cand]);rec=dict(b,gt=gt,bucket=S.at[i,'bucket'],target=bool(C.at[i,'target']),random=bool(C.at[i,'random']),reference_edit_oracle_dist=eo)
        for m in ['v4','reference','owner_center','owner_endpoints','pool']:rec[m+'_dist']=Lev.distance(b[m],gt)
        for m in ['center','endpoints']:
            d=oracle(lats[i][m],gt) if i in lats else base;rec[m+'_lattice_dist']=d;rec[m+'_union_dist']=min(base,d);rec[m+'_joint_union_dist']=min(eo,d)
        rows.append(rec)
    D=pd.DataFrame(rows);D.to_csv(out/'scored.csv',index=False);summary=[]
    methods=['v4','reference','owner_center','owner_endpoints','pool','reference_edit_oracle','center_lattice','endpoints_lattice','center_union','endpoints_union','center_joint_union','endpoints_joint_union']
    for label,df in [('all',D),('hash',D[D.random]),('target',D[D.target]),('horizontal_cache',D[D.status=='decoded'])]:
        for bucket in ['Overall','26-35','36-55','56+']:
            d=df if bucket=='Overall' else df[df.bucket==bucket]
            if d.empty:continue
            for m in methods:
                dist=d[m+'_dist'];b=d.v4_dist;summary.append(dict(cohort=label,bucket=bucket,method=m,n=len(d),correct=int((dist==0).sum()),accuracy=float((dist==0).mean()),CER=float(dist.sum()/d['gt'].str.len().sum()),rescued=int(((b>0)&(dist==0)).sum()),regressed=int(((b==0)&(dist>0)).sum()),better_ED=int((dist<b).sum()),worse_ED=int((dist>b).sum()),edit_errors=int(dist.sum())))
    Q=pd.DataFrame(summary);Q.to_csv(out/'summary.csv',index=False)
    V=pd.read_csv(z.open('view_scores.csv'),keep_default_na=False);CS=pd.read_csv(z.open('candidate_scores.csv'),keep_default_na=False);keys=['id','start','end','new_edit'];ms=['point','uniform','flank','full_view','max_window'];V[ms]=V[ms].apply(pd.to_numeric);G=V.groupby(keys+['group'])[ms].median().groupby(level=list(range(4))).max().reset_index();G=G.merge(CS[['id','start','end','new','target_exact']].rename(columns={'new':'new_edit'}),on=keys,validate='one_to_one');T=G[G.target_exact.astype(str).str.lower()=='true'];pd.DataFrame([dict(method=m,positive_target_exact_images=T[T[m]>0].id.nunique(),target_images=191) for m in ms]).to_csv(out/'r4_corrected_recovery.csv',index=False)
    assert all(sha((out/n).read_bytes())==h for n,h in seal.items());(out/'audit.json').write_text(json.dumps(dict(n=len(D),decoded=int((D.status=='decoded').sum()),cache_count=len(hashes),blind_seal=seal,r4_sha256=sha(Path(a.r4).read_bytes()),r2_sha256=sha(Path(a.r2).read_bytes()),limitations=['Reused LTB, target GT-selected, hash not independent holdout','37-class normalized posterior, not raw 95-class logits','Horizontal only; V4 fallback for other routes','Linear spatial projection; independent cell choices may duplicate/omit tokens, permissive oracle not global bound','Greedy runs only, failure not proof of absent visual evidence','Owner/pool diagnostic not production decoder','Cache hashes recorded now, not individually sealed in original run']),indent=2))
    print(Q[(Q.cohort.isin(['hash','target']))&(Q.bucket=='Overall')].to_string(index=False));print(D.status.value_counts());print('R5_CPU_AUDIT_COMPLETE')
if __name__=='__main__':main()
