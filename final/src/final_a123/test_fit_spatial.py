import hashlib, numpy as np
from fit_spatial import fit_policy
from scipy.special import softmax
rng=np.random.default_rng(406)
records=[];labels={}
for i in range(30):
    x=rng.normal(size=(2,118));k=str(i);g=['a','b','z'][i%3]
    # three target classes: exact rescue, regression, neither
    records.append(dict(key=k,group=str(i//2),partition='train',anchor='a',candidates=['b','a','c'],features=x.tolist(),feature_hash=hashlib.sha256(x.tobytes()).hexdigest()))
    labels[k]=g
template=dict(method='SCERV',policy=[0.,.5,0.],reference_comparator_policies={'strict_guard':[0.,.5,0.]},classes=[0,1,2],features=118,n=1627)
p,report=fit_policy(records,labels,template,30,15)
assert report['pairs']==60 and p['n']==30 and len(p['mean'])==118 and len(p['exact_coef'])==3
assert np.isfinite(p['character_coef']).all()
records[0]['partition']='internal_val'
try:fit_policy(records,labels,template,30,15)
except AssertionError:pass
else:raise AssertionError('validation record accepted')
records[0]['partition']='train';records[0]['features'][0][0]+=1
try:fit_policy(records,labels,template,30,15)
except AssertionError:pass
else:raise AssertionError('tampered feature accepted')
print('SPATIAL_REFIT_FIXTURE_PASS',report)
