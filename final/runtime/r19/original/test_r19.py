import json,glob,sys,zipfile
from pathlib import Path
import numpy as np
from reliability import tables,prepare,predict,fit,image_features,norm,design
from run_r19 import synth,diagnostic
import run_r18 as r18
from PIL import Image

def selftest():
 p=Path(__file__).parent
 # Three source probabilities, one missing. Replay must reproduce known baseline.
 cal={'weights':[.1,.2,.7],'temperatures':[1.,1.,1.]}
 r={'key':'k','source_group':'k','baseline':{'text':'bad','posterior':[.2/.9,.7/.9],'pred':{'motion':'good'},'crops':1,'spatial_used':False},'trace':{'candidates':['good','bad'],'full_table':[None,[1.,0.],[0.,1.],None],'spatial_table':[None]*4,'raw_full':[None,[0.,None],[None,0.],None],'raw_spatial':[None]*4},'image_features':[0.]*7}
 P,A=tables(r,cal);assert A.tolist()==[False,True,True]
 d=diagnostic(r,'good',cal);assert d['s2_top_correct'] and d['weighted_margin'][2]<0
 rows=[]
 for i in range(30):
  x=prepare(r,'good' if i%2 else 'bad',cal,True);x['group']=str(i);x['g'][0]=i;rows.append(x)
 m=fit(rows,.1,True);q,w=predict(rows[0],m);assert np.isclose(q.sum(),1) and w[0]==0
 assert len(image_features(Image.new('RGB',(20,20))))==7
 print('R19_SELFTEST_PASS')
if __name__=='__main__':selftest()
