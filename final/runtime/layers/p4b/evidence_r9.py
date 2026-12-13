"""GT-blind R9 cross-view evidence, no candidate additions or policy fitting."""
import numpy as np
import hashlib

def project_scores(ref,xs,views,candidates,R6):
    assert views and len(ref)==len(xs) and all(np.isfinite(xs))
    assert all(a<=b for a,b in zip(xs,xs[1:]))
    lo=min(a for a,b,g,q in views);hi=max(b for a,b,g,q in views)
    assert hi>lo
    for a,b,g,q in views:
        assert a<b and q.ndim==2 and q.shape[1]==37 and len(q)>0
        assert np.isfinite(q).all() and np.allclose(np.exp(q).sum(1),1,atol=1e-6)
    cache={};out={}
    for y in candidates:
        assert all(c in R6.E for c in y)
        xx=R6.project(ref,y,xs,lo,hi);assert len(xx)==len(y)
        local=[];counts=np.zeros(len(y),int)
        for k,(a,b,g,q) in enumerate(views):
            ids=[i for i,x in enumerate(xx) if a<=x<=b];counts[ids]+=1
            s=''.join(y[i] for i in ids);key=(k,s)
            if key not in cache:cache[key]=float(R6.ctc(q,np.array([R6.E[c] for c in s],np.int64)))
            v=cache[key];assert not np.isnan(v) and not np.isposinf(v)
            local.append(dict(text=s,indices=ids,log_ctc=v if np.isfinite(v) else None,finite=bool(np.isfinite(v))))
        out[y]=dict(coords=[float(x) for x in xx],coverage=counts.tolist(),views=local)
    return out

def verify_features(rows,features,base,views):
    """Independently reproduce R7 mean group scores from saved raw scores."""
    groups=sorted({g for a,b,g,q in views});idx=[[i for i,v in enumerate(views) if v[2]==g] for g in groups]
    def means(r):
        a=np.array([x['log_ctc'] for x in r['views']],dtype=float)
        return np.array([a[ix].mean() for ix in idx])
    b=means(rows[base]);assert np.isfinite(b).all()
    by={x['y']:x for x in features}
    for y,r in rows.items():
        m=means(r)
        assert bool(np.isfinite(m).all())==(y in by),('finite parity',y)
        if y in by:
            assert np.isclose(m.mean(),by[y]['candidate_mean_ctc'],rtol=0,atol=1e-7)
            assert np.isclose((m-b).mean(),by[y]['mean_group_delta'],rtol=0,atol=1e-7)
    return len(by)
