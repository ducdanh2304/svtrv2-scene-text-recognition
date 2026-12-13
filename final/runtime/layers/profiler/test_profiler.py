import ast,copy,hashlib,json,unittest
from pathlib import Path
from types import SimpleNamespace
from profiler import Profile,instrument_source,parity,STAGES
P=Path(__file__).parent
class Strip(ast.NodeTransformer):
 def visit_With(self,node):
  self.generic_visit(node)
  if len(node.items)==1 and ast.unparse(node.items[0].context_expr).startswith('self._d1.stage('):return node.body
  return node
class Worker:
 def __init__(self):self.key=None
 def predict(self,im):self.key=im;return im
 def score(self,ss):
  if any(len(s)>4 for s in ss):return dict(scores=None,reason='candidate_exceeds_eos_capacity',supported_len=4)
  return dict(scores={s:-float(len(s)) for s in ss},reason=None,supported_len=4)
class Tests(unittest.TestCase):
 def test_ast_identical(self):
  p=P/'reference_source/backend/efficient_global_r15.py'
  tree=ast.parse(p.read_text());orig=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='_batch_evidence')
  new=ast.parse(instrument_source(p)).body[0];compile(ast.Module(body=[new],type_ignores=[]),'test','exec')
  self.assertEqual(ast.dump(orig),ast.dump(Strip().visit(new)))
 def test_ar_repeat_scope_and_support(self):
  w=Worker();p=Profile(lambda:None)
  with p.observe_ar(w,lambda x:x):
   w.predict('view1');w.score(['a','ab']);w.score(['a','abcd']);w.score(['abcde','a']);w.predict('view2');w.score(['a']);w.predict('view1');w.score(['a'])
  es=[e for e in p.events if e['kind']=='score'];self.assertEqual([e['repeated_valid'] for e in es],[0,1,0,0,1]);self.assertEqual([e['valid'] for e in es],[2,2,0,1,1]);self.assertNotIn('predict',w.__dict__);self.assertNotIn('score',w.__dict__)
 def test_restore_on_exception(self):
  w=Worker();p=Profile(lambda:None)
  with self.assertRaises(ValueError):
   with p.observe_ar(w,lambda x:x):raise ValueError()
  self.assertNotIn('predict',w.__dict__)
 def test_parity(self):
  a=dict(text='a',candidates=['a','b'],pred={},r9={},crops=1,spatial_used=False,posterior=[.8,.2]);b=copy.deepcopy(a);self.assertTrue(parity(a,b)['passed']);b['candidates'].reverse();self.assertFalse(parity(a,b)['passed']);b=copy.deepcopy(a);b['posterior']=[.801,.199];self.assertFalse(parity(a,b)['passed'])
 def test_manifest(self):
  m=json.loads((P/'profile_manifest.json').read_text());self.assertEqual(len(m),64);self.assertEqual(len({r['key'] for r in m}),64);self.assertEqual({r['split'] for r in m},{'train'});self.assertEqual(len({(r['dataset'],r['condition']) for r in m}),8);self.assertEqual(len(json.loads((P/'historical_blind_reference.json').read_text())),64)
if __name__=='__main__':unittest.main(verbosity=2)
