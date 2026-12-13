"""Check package file hashes, compile Python and verify the assembled runtime locks."""
import hashlib, json, subprocess, sys, tempfile
from pathlib import Path
R=Path(__file__).resolve().parents[1]
def main():
 h=json.loads((R/'SHA256.json').read_text());
 for n,v in h.items():assert hashlib.sha256((R/n).read_bytes()).hexdigest()==v,n
 count=0
 for n in h:
  if n.endswith('.py'):
   f=R/n;compile(f.read_bytes(),str(f),'exec');count+=1
 with tempfile.TemporaryDirectory() as d:subprocess.run([sys.executable,str(R/'scripts/prepare_source.py'),'--work',str(Path(d)/'work')],check=True)
 print('PACKAGE_SOURCE_PASS',len(h),'files;',count,'Python modules compiled')
if __name__=='__main__':main()
