"""Stage the original source layers only; no model files, data or GPU execution."""
import argparse, hashlib, json, shutil
from pathlib import Path
R=Path(__file__).resolve().parents[1]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--work',type=Path,required=True);a=p.parse_args();w=a.work.resolve();w.mkdir(parents=True,exist_ok=False)
 root=w/'E2E_final';out=w/'r15';pkg=w/'r16d1_profiler'
 shutil.copytree(R/'runtime/E2E_final',root);shutil.copytree(R/'runtime/r15',out)
 shutil.copy2(R/'runtime/E2E_final.gitignore.original',root/'.gitignore')
 for f in (out/'backend').glob('*.py'):shutil.copy2(f,root/'src/str_e2e/backends'/f.name)
 shutil.copytree(R/'runtime/layers/profiler',pkg)
 for name in ('d2','d3','d5'):
  for f in (R/'runtime/layers'/name).iterdir():
   target=pkg/(f'README_{name.upper()}.md' if f.name=='README.md' else f.name);shutil.copy2(f,target)
 for f in (R/'runtime/r19/original').iterdir():shutil.copy2(f,pkg/f.name)
 shutil.copy2(R/'runtime/r19/patched/run_r19.py',pkg/'run_r19.py')
 shutil.copytree(R/'runtime/layers/p4b',pkg,dirs_exist_ok=True)
 for f in (R/'src/final_a123').iterdir():
  if f.is_file() and f.name!='README.md':shutil.copy2(f,pkg/f.name)
 scope=root/'research_upstream/experiments/long-text-recognition/src'
 locks=json.loads((pkg/'previous_runtime_lock.json').read_text())['sources']
 for n,h in locks.items():
  if n.startswith('str_e2e.backends.'): f=root/'src/str_e2e/backends'/(n.rsplit('.',1)[-1]+'.py')
  elif (out/(n+'.py')).is_file(): f=out/(n+'.py')
  else:f=scope/(n+'.py')
  assert sha(f)==h,(n,f)
 print('SOURCE_RUNTIME_LOCK_PASS',len(locks));print('Source only; use original notebook for assets, environment, GPU evaluation.')
if __name__=='__main__':main()
