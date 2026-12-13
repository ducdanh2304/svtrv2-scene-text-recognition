import numpy as np
import ablation_infer as A
from reliability import tables
import json
from pathlib import Path
p=Path(__file__).parent
pol=json.loads((p/'final_candidate_policy.json').read_text())
cal={'temperatures':[1.,1.,1.],'weights':[1.,1.,1.]}
c=['abc','abd']
trace={'candidates':c,'raw_full':[[-1.,-2.]]*4,'raw_spatial':[None]*4,'view_masses':[[] for _ in range(4)],'view_weights':[],'full_table':[[.7,.3]]*4,'spatial_table':[None]*4}
b=dict(text='abc',candidates=c,posterior=[.7,.3],pred=dict(b0='abc',motion='abd',fuse='abd',scope=None,scope_s2=None),r9={'r9':None,'status':'ablation_disabled'},crops=1,spatial_used=False)
raw=dict(key='test',source_group='test',baseline=b,trace=trace)
pred,x=A.infer(raw,{'available':False},cal,pol)
assert x.shape==(1,118) and np.isfinite(x).all()
assert np.all(x[:,12:18]==0) and np.all(x[:,46:118]==0)
assert pred['strict_guard'] in c
print('ABLATION_MISSING_FEATURES_PASS')
