"""Exact source-locked ablation of the deployed pipeline; no fitting."""
import ast, hashlib
EXPECTED='04e7c2ca78d85d131d6a4262c5518fe8c9fa7fb81141788a9eb2f76f5e1bcb72'
def patch(source):
    assert hashlib.sha256(source.encode()).hexdigest()==EXPECTED
    def sub(a,b):
        nonlocal source
        assert source.count(a)==1,a
        source=source.replace(a,b,1)
    sub("            result,cap,r9=capture_r9(self.scope.scope,self.scope.recognizer,im,self.r9_model)\n            ref=result['safe_scope']; b0=result['original_svtrv2_full12']; spans=cap['spans']",
        """            global_only=getattr(self,'ablate_global_only',False)
            if global_only:
                # Genuine no-SCOPE execution: one native full-image forward, no geometry/R9.
                full_z0=self.scope.recognizer.base._forward_grouped([im],max_ratio=12)[0]
                b0=LT.greedy_ctc(full_z0,self.chars);ref=b0
                spans=[(0,im.width)]
                cap=dict(spans=spans,parts=[im],base=[full_z0],extra=[],extra_spans=[],angle=0)
                r9=dict(v4=None,r9=None,route='disabled',status='ablation_disabled',finite_n=0)
            else:
                result,cap,r9=capture_r9(self.scope.scope,self.scope.recognizer,im,self.r9_model)
                ref=result['safe_scope']; b0=result['original_svtrv2_full12']; spans=cap['spans']""")
    sub("            scope_s2=None if lite else self.scope.scope.predict_image(im,self.s2rec)['safe_scope']\n            full_z0=self.scope.recognizer.base._forward_grouped([im],max_ratio=12)[0]",
        """            scope_s2=None if (lite or global_only) else self.scope.scope.predict_image(im,self.s2rec)['safe_scope']
            if not global_only:
                full_z0=self.scope.recognizer.base._forward_grouped([im],max_ratio=12)[0]""")
    sub("s2_scope_executed=not lite)","s2_scope_executed=not (lite or global_only),global_only=global_only)")
    sub("            full_texts=[b0,ref,motion.text,full_rp.text,full_wp.text,full_fuse.text,scope_s2]",
        """            full_texts=[b0,motion.text,full_rp.text,full_wp.text,full_fuse.text] if global_only else [b0,ref,motion.text,full_rp.text,full_wp.text,full_fuse.text,scope_s2]""")
    sub("            events=E7.mapped_events(norm(ref),AX.reference_events(cap['base'],spans,self.chars)) if norm(ref) else []",
        "            events=E7.mapped_events(norm(ref),AX.reference_events(cap['base'],spans,self.chars)) if not global_only and norm(ref) else []")
    sub("pred=dict(b0=b0,scope=ref,motion=motion.text", "pred=dict(b0=b0,scope=None if global_only else ref,motion=motion.text")
    return source

def install(C,source):
    source=patch(source); node=ast.parse(source).body[0].body[0]
    loc={};exec(compile(ast.Module(body=[node],type_ignores=[]),'ablation_backend.py','exec'),C._batch_evidence.__globals__,loc)
    C._batch_evidence=loc['_batch_evidence']
    return source
