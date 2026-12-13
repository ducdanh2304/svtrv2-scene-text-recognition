"""Diagnostic profiling only. Never use these synchronized timings as acceptance latency."""
import collections, contextlib, functools, time, os, subprocess
class Profile:
    def __init__(self, sync=lambda:None):
        self.sync=sync;self.stack=[];self.inclusive=collections.Counter();self.exclusive=collections.Counter();self.calls=collections.Counter()
    def wrap(self,name,fn):
        @functools.wraps(fn)
        def call(*args,**kwargs):
            self.sync(); start=time.perf_counter();frame=[0.];self.stack.append(frame)
            try:return fn(*args,**kwargs)
            finally:
                self.sync();dt=(time.perf_counter()-start)*1000;self.stack.pop()
                self.inclusive[name]+=dt;self.exclusive[name]+=max(0.,dt-frame[0]);self.calls[name]+=1
                if self.stack:self.stack[-1][0]+=dt
        return call
    @contextlib.contextmanager
    def install(self,targets):
        saved=[]
        try:
            for name,obj,key in targets:
                isdict=isinstance(obj,dict)
                old=obj[key] if isdict else getattr(obj,key)
                had=isdict or key in vars(obj)
                new=self.wrap(name,old)
                if isdict:obj[key]=new
                else:setattr(obj,key,new)
                saved.append((obj,key,old,had,isdict))
            yield
        finally:
            for obj,key,old,had,isdict in reversed(saved):
                if isdict:obj[key]=old
                elif had:setattr(obj,key,old)
                else:delattr(obj,key)
    def report(self):
        assert not self.stack
        return {k:dict(calls=self.calls[k],inclusive_ms=self.inclusive[k],exclusive_ms=self.exclusive[k]) for k in sorted(self.calls)}
def profile_subset(data,per_stratum=5):
    by=collections.defaultdict(list)
    for r,im in data:by[(r['bucket'],r['view'])].append((r,im))
    # Stable evenly spaced indices; independent of labels and predictions.
    result=[]
    for k,items in sorted(by.items()):
        items=sorted(items,key=lambda row:row[0]['key'])
        n=min(per_stratum,len(items))
        result.extend(items[(2*i+1)*len(items)//(2*n)] for i in range(n))
    return result
def smi_snapshot():
    try:
        p=subprocess.run(['nvidia-smi','--query-compute-apps=pid,used_gpu_memory','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=8,check=True)
        return {'status':'ok','rows':p.stdout.strip().splitlines()}
    except Exception as e:return {'status':'unavailable','reason':str(e)}
