import hashlib,io,json,math,zipfile,itertools,argparse
from pathlib import Path
from collections import defaultdict
import numpy as np,pandas as pd
from numba import njit
from rapidfuzz.distance import Levenshtein as Lev
A='0123456789abcdefghijklmnopqrstuvwxyz'; E={c:i+1 for i,c in enumerate(A)}
def sha(b):return hashlib.sha256(b).hexdigest()
@njit(cache=True)
def ctc(q,y):
    p=np.full(2*len(y)+1,-np.inf);p[0]=0.
    for t in range(len(q)):
        n=np.full(len(p),-np.inf)
        for s in range(len(p)):
            k=0 if s%2==0 else y[s//2];v=p[s]
            if s>0:v=np.logaddexp(v,p[s-1])
            if s>2 and s%2 and y[s//2]!=y[s//2-1]:v=np.logaddexp(v,p[s-2])
            n[s]=v+q[t,k]
        p=n
    return p[0] if len(y)==0 else np.logaddexp(p[-1],p[-2])
def project(ref,y,xs,lo,hi):
    if not ref:return [lo+(hi-lo)*(i+.5)/len(y) for i in range(len(y))]
    out=[None]*len(y)
    for tag,a,b,c,d in Lev.opcodes(ref,y):
        if tag=='equal':out[c:d]=xs[a:b]
        elif tag=='replace':out[c:d]=np.interp(np.linspace(0,b-a-1,d-c),np.arange(b-a),xs[a:b]).tolist()
        elif tag=='insert':
            l=xs[a-1] if a else lo;r=xs[a] if a<len(xs) else hi
            out[c:d]=[l+(r-l)*(k+1)/(d-c+1) for k in range(d-c)]
    assert all(x is not None for x in out) and all(a<=b for a,b in zip(out,out[1:]));return out
def tests():
    p=np.random.default_rng(8).random((4,3));p/=p.sum(1,keepdims=True)
    for y in [(),(1,),(1,1),(1,2),(2,1,2),(1,1,1)]:
        prob=sum(np.prod([p[t,k] for t,k in enumerate(path)]) for path in itertools.product(range(3),repeat=4) if tuple(k for i,k in enumerate(path) if k and (i==0 or path[i-1]!=k))==y)
        assert np.isclose(np.exp(ctc(np.log(p),np.array(y,np.int64))),prob)
    assert project('ab','axb',[10,30],0,40)==[10,20,30];assert project('ab','xabz',[10,30],0,40)==[5,10,30,35]
    print('CTC_EXHAUSTIVE_AND_PROJECTION_PASS',flush=True)
def runs(q,a,b):
    y=q.argmax(1);cuts=np.r_[0,np.flatnonzero(y[1:]!=y[:-1])+1,len(y)]
    return [(a+(l+r)/2/len(y)*(b-a),A[y[l]-1]) for l,r in zip(cuts[:-1],cuts[1:]) if y[l]]
def paths(vs,K):
    spans=sorted({(a,b) for a,b,g,q in vs});cs=sorted({(a+b)/2 for a,b in spans});edges=sorted({x for s in spans for x in s}|{(a+b)/2 for a,b in zip(cs[:-1],cs[1:])});beam=[(0.,'')];rr=[(a,b,g,runs(q,a,b)) for a,b,g,q in vs]
    for l,r in zip(edges[:-1],edges[1:]):
        groups=defaultdict(list)
        for a,b,g,v in rr:
            if a<=l and b>=r:groups[g].append(''.join(c for x,c in v if l<=x<r))
        if not groups:return []
        opts=defaultdict(float)
        for ss in groups.values():
            for s in ss:opts[s]+=1/len(ss)/len(groups)
        nxt={}
        for p,y in beam:
            for s,w in opts.items():nxt[y+s]=max(nxt.get(y+s,-math.inf),p+math.log(w))
        beam=sorted(((p,y) for y,p in nxt.items()),key=lambda t:(-t[0],t[1]))[:K]
    return [y for _,y in beam]
def score(y,ref,xs,vs,cache):
    xx=project(ref,y,xs,min(a for a,b,g,q in vs),max(b for a,b,g,q in vs));groups=defaultdict(list)
    for k,(a,b,g,q) in enumerate(vs):
        s=''.join(c for c,x in zip(y,xx) if a<=x<=b);key=(k,s)
        if key not in cache:cache[key]=float(ctc(q,np.array([E[c] for c in s],np.int64)))
        groups[g].append(cache[key])
    return float(np.mean([np.mean(v) for v in groups.values()]))
def choose(pool,sc,b):return max(pool,key=lambda y:(sc[y],y==b,y)) if any(math.isfinite(sc[y]) for y in pool) else b
def main():
    p=argparse.ArgumentParser();p.add_argument('--r4',required=True);p.add_argument('--r2',required=True);p.add_argument('--r5',required=True);p.add_argument('--out',required=True);a=p.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=True);tests()
    z=zipfile.ZipFile(a.r4);r=zipfile.ZipFile(a.r2);f5=zipfile.ZipFile(a.r5);assert all(f.testzip() is None for f in [z,r,f5])
    jr=z.read('r4_scores_no_labels.jsonl');s=json.loads(z.read('r4_seal.json'));lock=json.loads(z.read('r4_lock.json'));assert sha(jr)==s['journal_sha256'] and sha(z.read('r4_lock.json'))==s['lock_sha256']
    raw=r.read('trace_GT_blind.jsonl');rs=json.loads(r.read('trace_seal.json'));assert sha(raw)==rs['trace_sha256']==lock['r2_trace'];assert sha(r.read('trace_run_lock.json'))==rs['lock_sha256']==lock['r2_lock']
    J={j['id']:j for j in map(json.loads,jr.splitlines())};assert set(J)==set(lock['ids']);R={j['id']:j for j in map(json.loads,raw.splitlines()) if j['id'] in J};del raw
    a5=json.loads(f5.read('results/audit.json'));assert sha(f5.read('results/predictions_blind.csv'))==a5['blind_seal']['predictions_blind.csv'];P=pd.read_csv(f5.open('results/predictions_blind.csv'),keep_default_na=False).set_index('id');assert set(P.index)==set(J)
    methods=['v4','global_ref','global_union32','global_union128'];rows=[];poolrows=[]
    for n,(i,j) in enumerate(sorted(J.items()),1):
        b=j['v4'];ref=j.get('reference') or b;assert P.at[i,'v4']==b==R[i]['prediction']['safe_scope'];rec=dict(id=i,route=j['route'],status='fallback',**dict.fromkeys(methods,b));pools={k:[b] for k in ['ref','union32','union128']};sc={b:None}
        if P.at[i,'status']=='decoded':
            data=z.read(f'logits/{i}.npz');assert sha(data)==j['cache_sha256'];f=np.load(io.BytesIO(data),allow_pickle=False);meta=json.loads(str(f['meta']));assert str(f['reference'])==ref
            vs=[(*v['span'],v['group'],f[f'q{k}']) for k,v in enumerate(meta)];xs=R[i]['trace']['generations'][0]['reference_x'];assert len(xs)==len(ref);assert all(np.isfinite(q).all() and np.allclose(np.exp(q).sum(1),1,atol=1e-6) for aa,bb,g,q in vs)
            pool=set([b,ref]+[ref[:c['start']]+c['new']+ref[c['end']:] for c in j['candidates']]);extra=set(P.loc[i,['owner_center','owner_endpoints','pool']]);ps=paths(vs,128);pools={'ref':sorted(pool),'union32':sorted(pool|extra|set(ps[:32])),'union128':sorted(pool|extra|set(ps))}
            cache={};sc={y:score(y,ref,xs,vs,cache) for y in pools['union128']};rec.update(status='decoded',global_ref=choose(pools['ref'],sc,b),global_union32=choose(pools['union32'],sc,b),global_union128=choose(pools['union128'],sc,b),n_finite=sum(math.isfinite(v) for v in sc.values()),base_finite=math.isfinite(sc[b]),n_views=len(vs))
        for k,v in pools.items():rec['n_'+k]=len(v)
        rows.append(rec);poolrows.append(dict(id=i,pools=pools,scores={y:v if v is not None and math.isfinite(v) else None for y,v in sc.items()}))
        if n%50==0:print('R6_BLIND',n,len(J),flush=True)
    pd.DataFrame(rows).to_csv(out/'predictions_blind.csv',index=False);(out/'hypotheses_blind.jsonl').write_text(''.join(json.dumps(v,allow_nan=False)+'\n' for v in poolrows));bs={n:sha((out/n).read_bytes()) for n in ['predictions_blind.csv','hypotheses_blind.jsonl']};(out/'blind_seal.json').write_text(json.dumps(bs,indent=2))
    S=pd.read_csv(r.open('research_predictions_scored.csv'),keep_default_na=False).set_index('id');C=pd.read_csv(z.open('cohort_images.csv')).set_index('id');scored=[]
    for rec,pr in zip(rows,poolrows):
        i=rec['id'];gt=S.at[i,'gt'];assert rec['v4']==S.at[i,'v4'];d=dict(rec,gt=gt,bucket=S.at[i,'bucket'],random=bool(C.at[i,'random']),target=bool(C.at[i,'target']))
        for m in methods:
            ops=Lev.editops(gt,d[m]);d[m+'_dist']=len(ops)
            for tag,k in [('replace','S'),('delete','D'),('insert','I')]:d[m+'_'+k]=sum(o.tag==tag for o in ops)
        for k,pool in pr['pools'].items():d['oracle_'+k+'_dist']=min(Lev.distance(gt,y) for y in pool)
        scored.append(d)
    D=pd.DataFrame(scored);D.to_csv(out/'scored.csv',index=False);Q=[]
    for cohort,df in [('hash',D[D.random]),('target',D[D.target]),('all',D)]:
        for bucket in ['Overall','26-35','36-55','56+']:
            d=df if bucket=='Overall' else df[df.bucket==bucket];N=d['gt'].str.len().sum();b=d.v4_dist
            for m in methods+['oracle_ref','oracle_union32','oracle_union128']:
                e=d[m+'_dist'];rr=dict(cohort=cohort,bucket=bucket,method=m,n=len(d),correct=int((e==0).sum()),accuracy=float((e==0).mean()),CER=float(e.sum()/N),errors=int(e.sum()),rescued=int(((b>0)&(e==0)).sum()),regressed=int(((b==0)&(e>0)).sum()),better_ED=int((e<b).sum()),worse_ED=int((e>b).sum()))
                if m in methods:rr.update({k:int(d[m+'_'+k].sum()) for k in 'SDI'})
                Q.append(rr)
    Q=pd.DataFrame(Q);Q.to_csv(out/'summary.csv',index=False);assert all(sha((out/n).read_bytes())==h for n,h in bs.items());(out/'audit.json').write_text(json.dumps(dict(n=len(D),decoded=int((D.status=='decoded').sum()),hash_n=int(D.random.sum()),target_n=int(D.target.sum()),inputs={Path(p).name:sha(Path(p).read_bytes()) for p in [a.r2,a.r4,a.r5]},limitations=['Finite reranking, not exact lattice solver','Reference alignment used for all hypothesis projections; greedy-lattice generation alone reference-free','Linear projection and deterministic edit alignment can cause crop-boundary errors','Equal group mean of log probabilities is composite score, not independent likelihood or calibrated posterior','32/128 beam budgets; greedy support score, deduplicated by max support; 32 is final prefix of 128 beam, not independent beam run','V4 included but not protected from regression','Cached horizontal only; V4 fallback elsewhere','Exploratory reused LTB, hash cohort not independent','Oracle uses GT after sealed predictions']),indent=2));print(Q[(Q.cohort=='hash')&(Q.bucket=='Overall')].to_string(index=False));print('R6_COMPLETE',flush=True)
if __name__=='__main__':main()
