import unittest,sys,types,tempfile,importlib.util
from pathlib import Path
import numpy as np
from adaptive_d3 import *
class Tests(unittest.TestCase):
 def test_features(self):
  p=np.array([[.1,.8,.1],[.8,.1,.1]])
  a=features([p]*3,['a']*3,['A']*3,(10,5),2,lambda z:z)
  self.assertEqual(len(a),len(FEATURE_NAMES));self.assertFalse(expand('consensus',{},a));self.assertTrue(expand('full',{},a))
  b=features([p]*3,['a']*3,['b']*3,(10,5),2,lambda z:z);self.assertTrue(expand('consensus',{},b))
 def test_variants(self):
  rec=dict(seed_raw=['AB'],full_raw=['AB','aB'],seed_local='ab',full_local='ab')
  self.assertTrue(necessity(rec,['ab'],True)['needed']);self.assertFalse(necessity(rec,['xy'],True)['needed']);self.assertFalse(necessity(rec,['ab'],False)['needed'])
  rec['seed_local']='xy';self.assertTrue(necessity(rec,[],False)['needed'])
 def test_no_data(self):self.assertTrue(fit_gate([])['always_expand'])
 def test_fit(self):
  r=[]
  for i in range(100):
   x=[float(i%2)]*len(FEATURE_NAMES);r.append(dict(features=x,needed=bool(i%2),source_group=str(i//2)))
  p=fit_gate(r);self.assertFalse(p['always_expand']);self.assertGreater(p['oof_skip'],0);self.assertEqual(p['oof_missed'],0);self.assertTrue(expand('learned',p,[1.]*len(FEATURE_NAMES)))
 def test_patch_locked(self):
  # Load only the exact archived class AST, with minimal placeholder globals.
  import ast
  path=Path(__file__).parent/'reference_source/backend/efficient_global_r15.py'
  if not path.exists():path=Path(__file__).parent/'base/reference_source/backend/efficient_global_r15.py'
  tree=ast.parse(path.read_text());cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='GlobalEfficientR15')
  s='class GlobalEfficient: pass\n'+ast.get_source_segment(path.read_text(),cls)+'\n'
  with tempfile.TemporaryDirectory() as d:
   f=Path(d)/'locked_test.py';f.write_text(s);spec=importlib.util.spec_from_file_location('locked_test',f);mod=importlib.util.module_from_spec(spec);sys.modules['locked_test']=mod;spec.loader.exec_module(mod)
   C,derived=build_class(mod.GlobalEfficientR15);self.assertTrue(issubclass(C,mod.GlobalEfficientR15));self.assertNotIn('def predict_evidence',derived);self.assertIn('d3_necessity',derived);compile(derived,'derived','exec')
   del sys.modules['locked_test']
if __name__=='__main__':unittest.main()
