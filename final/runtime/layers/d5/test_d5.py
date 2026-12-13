import numpy as np
from verify_d5 import selftest,feature,pool,build_class
from analyze_d5 import fit,predict,audit

def tests():
    selftest()
    # Known mixture whose pair order reverses on deleting an unrelated candidate.
    t={'candidates':['a','b','c'],'raw_full':[np.log([.6,.3,.1]).tolist(),np.log([.01,.2,.79]).tolist(),None,None],'raw_spatial':[None]*4}
    cal={'weights':[.5,.5,0.],'temperatures':[1.,1.,1.]}
    p=pool(t,cal,[0,1,2]);q=pool(t,cal,[0,1]);assert p[0]>p[1] and q[0]<q[1]
    r={'key':'k','trace':t,'baseline':{'posterior':p.tolist(),'text':'a'}}
    assert audit(r,cal)['flips']>=1
    assert np.array_equal(feature(t,0,1),feature({'candidates':['a','b'],'raw_full':[x[:2] if x else None for x in t['raw_full']],'raw_spatial':[None]*4},0,1))
    # Train synthetic groups; one-sided missing mass handled without infinities.
    rows=[];labels={}
    for i in range(25):
        k=str(i);rows.append(dict(key=k,source_group=k,trace=t));labels[k]='a'
    coef,meta=fit(rows,labels);assert coef.shape==(26,) and meta['status']=='FIT' and np.isfinite(coef).all()
    assert predict(r,np.zeros(26),.8)=='a'
    print('D5_CPU_TESTS_PASS')
if __name__=='__main__':tests()
