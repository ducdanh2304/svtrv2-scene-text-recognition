"""D5: raw evidence capture and fixed-pool pairwise diagnostic. No GT in capture."""
import inspect,sys,math
import numpy as np


def safe(x):
    return None if x is None else [float(v) if np.isfinite(v) else None for v in x]


def combine_raw(rows,weights):
    valid=[(np.asarray(x),float(w)) for x,w in zip(rows,weights) if x is not None and w>0 and np.isfinite(x).any()]
    if not valid:return None
    total=sum(w for _,w in valid)
    return sum(x*(w/total) for x,w in valid)


def build_class(original):
    s=inspect.getsource(original)
    s=s.replace('class GlobalEfficientR15(GlobalEfficient):','class GlobalCaptureD5(GlobalEfficientR15):',1)
    a=s.index('    def predict_evidence(');b=s.index('    def _batch_evidence(',a);s=s[:a]+s[b:]
    def patch(old,new):
        nonlocal s
        assert s.count(old)==1,old
        s=s.replace(old,new,1)
    patch('full=[prob(raw_masses(candidates,z,self.chars,pool_raw)) for z in full_zs]', 'raw_full=[raw_masses(candidates,z,self.chars,pool_raw) for z in full_zs]\n            full=[prob(x) for x in raw_full]')
    patch('full.append(prob(a) if a is not None else None)', 'full.append(prob(a) if a is not None else None); raw_full.append(a)')
    patch('spatial=[None]*4; spatial_used=False','spatial=[None]*4; spatial_used=False; raw_spatial=[None]*4; tables=[[] for _ in range(4)]; weights=[]')
    patch('spatial=[combine_views(v,weights) for v in tables];spatial_used=any(p is not None for p in spatial)', 'spatial=[combine_views(v,weights) for v in tables];spatial_used=any(p is not None for p in spatial)\n                raw_spatial=[d5_combine(v,weights) for v in tables]')
    patch('            b,s,r,w=[average(f,p) for f,p in zip(full,spatial)]','            self.d5_trace=dict(candidates=list(candidates),raw_full=[d5_safe(x) for x in raw_full],raw_spatial=[d5_safe(x) for x in raw_spatial],view_masses=[[d5_safe(x) for x in v] for v in tables],view_weights=list(map(float,weights)),full_table=[d5_safe(x) for x in full],spatial_table=[d5_safe(x) for x in spatial])\n            b,s,r,w=[average(f,p) for f,p in zip(full,spatial)]')
    env=dict(vars(sys.modules[original.__module__]));env.update(GlobalEfficientR15=original,d5_safe=safe,d5_combine=combine_raw)
    exec(compile(s,'<D5 derived backend>','exec'),env)
    return env['GlobalCaptureD5'],s


def prob(x):
    if x is None:return None
    a=np.array([v if v is not None else -np.inf for v in x],float)
    d=np.logaddexp.reduce(a)
    return np.exp(a-d) if np.isfinite(d) else None


def pool(trace,cal,ids):
    # Counterfactual restriction of frozen masses, not re-execution with changed raw variants.
    selected=[]
    for f,s in zip(trace['raw_full'],trace['raw_spatial']):
        orig=s if s is not None and any(v is not None for v in s) else f
        selected.append(prob([orig[i] for i in ids]) if orig is not None else None)
        if orig is not None and selected[-1] is None and any(v is not None for v in orig):return None
    art=[x for x in selected[2:] if x is not None]
    table=selected[:2]+[np.mean(art,axis=0) if art else None]
    ps=[];ws=[]
    for x,w,t in zip(table,cal['weights'],cal['temperatures']):
        if x is None or w<=0:continue
        with np.errstate(divide='ignore'):p=prob((np.log(x)/t).tolist())
        ps.append(p*w);ws.append(w)
    if not ws:return None
    return sum(ps)/sum(ws)


def feature(trace,i,j):
    # Antisymmetric; no candidate-pool posterior, rank, GT, ID, or dataset label.
    c=trace['candidates'];a,b=c[i],c[j];li,lj=max(1,len(a)),max(1,len(b));v=[]
    for x in trace['raw_full']+trace['raw_spatial']:
        p,q=(x[i],x[j]) if x is not None else (None,None)
        both=p is not None and q is not None
        v.extend([np.clip((p-q)/max(li,lj),-30,30) if both else 0., np.clip(p/li-q/lj,-30,30) if both else 0.,float(p is not None)-float(q is not None)])
    v.extend([(len(a)-len(b))/max(li,lj),float(bool(a))-float(bool(b))])
    return np.asarray(v,float)


def selftest():
    t={'candidates':['abc','ab',''], 'raw_full':[[-1.,-3.,None],[-4.,-2.,-8.],None,None], 'raw_spatial':[None]*4}
    c={'weights':[.5,.5,0.],'temperatures':[1.,1.,1.]}
    assert np.allclose(feature(t,0,1),-feature(t,1,0))
    assert np.isclose(pool(t,c,[0,1,2]).sum(),1)
    assert np.isclose(pool(t,c,[0,1]).sum(),1)
    assert np.all(np.isfinite(feature(t,0,2)))
    assert np.allclose(combine_raw([[-1.,-2.],[-3.,-4.]],[1,1]),[-2.,-3.])
    print('D5_SELFTEST_PASS')
if __name__=='__main__':selftest()
