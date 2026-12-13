import unittest
from reuse_ar import reuse
class Worker:
 def __init__(self):self.current=None;self.calls=[]
 def predict(self,im):self.current=im;self.calls.append(('p',im));return {'text':im}
 def score(self,ss):
  self.calls.append(('s',self.current,list(ss)))
  reason='native_no_eos' if self.current=='bad' else 'candidate_exceeds_eos_capacity' if any(len(s)>3 for s in ss) else None
  return dict(status='ok',scores=None if reason else {s:None if '?' in s else -float(len(s)) for s in ss},reason=reason,supported_len=3,projection='head',prefix_preflight=True)
class Tests(unittest.TestCase):
 def test_modes(self):
  for mode in ('baseline','predict','scores','both'):
   w=Worker()
   with reuse(w,lambda x:x,mode) as st:
    w.predict('A');a=w.score(['a','?']);w.predict('A');b=w.score(['a','?','bb']);c=w.score(['a']);self.assertEqual(b['scores'],{'a':-1.,'?':None,'bb':-2.});self.assertEqual(c['scores'],{'a':-1.});self.assertEqual(st['predict_reused'],int(mode in ('predict','both')));self.assertEqual(st['raw_reused'],3 if mode in ('scores','both') else 0)
 def test_overlength(self):
  w=Worker()
  with reuse(w,lambda x:x,'both'):
   w.predict('A');w.score(['a']);self.assertIsNone(w.score(['a','xxxx'])['scores']);self.assertEqual(w.score(['a'])['scores'],{'a':-1.})
 def test_native_no_eos(self):
  w=Worker()
  with reuse(w,lambda x:x,'both'):
   w.predict('bad');self.assertIsNone(w.score(['a'])['scores']);self.assertIsNone(w.score(['a'])['scores'])
 def test_view_switch(self):
  w=Worker()
  with reuse(w,lambda x:x,'both') as st:
   w.predict('A');w.score(['a']);w.predict('B');w.score(['a']);w.predict('A');w.score(['a']);self.assertEqual(st['predict_rpc'],3);self.assertEqual(st['raw_reused'],1)
 def test_reset_restore(self):
  w=Worker()
  with self.assertRaises(ValueError):
   with reuse(w,lambda x:x,'both'):w.predict('A');w.score(['a']);raise ValueError()
  self.assertNotIn('predict',w.__dict__);self.assertNotIn('score',w.__dict__)
  with reuse(w,lambda x:x,'both') as st:w.predict('A');w.score(['a']);self.assertEqual(st['raw_reused'],0)
if __name__=='__main__':unittest.main()
