import hashlib, textwrap
EXPECTED_DERIVED_SHA='fb1b90788fba8ba3a31e55fcbab22e905e0812f2c17d1d58fd988cd66a71b0ac'
def patch_backend(source):
    def sub(old,new):
        nonlocal source
        assert source.count(old)==1,old
        source=source.replace(old,new,1)
    sub("            motion=self.motion.predict(im)\n            scope_s2=self.scope.scope.predict_image(im,self.s2rec)['safe_scope']",
        """            # Architecture intervention depends only on live spatial decomposition.
            mode=getattr(self,'spatial_mode','baseline')
            assert mode in ('baseline','native_spatial','native_spatial_lite')
            lean=(mode!='baseline' and len(spans)>1)
            lite=(lean and mode=='native_spatial_lite')
            motion=self.motion.predict(im)
            scope_s2=None if lite else self.scope.scope.predict_image(im,self.s2rec)['safe_scope']""")
    sub("            views=[im]+[crop for _,crop in other]",
        "            views=[im]+([] if lean else [crop for _,crop in other])")
    sub("            spatial_cache={i:(zs2[k+1],r3s[k+1]) for k,(i,_) in enumerate(other)}",
        """            spatial_cache={} if lean else {i:(zs2[k+1],r3s[k+1]) for k,(i,_) in enumerate(other)}
            if lite:
                # Actual full-image S2 nomination, not fabricated spatial evidence.
                scope_s2=LT.greedy_ctc(full_z2,self.chars)
            self.spatial_audit=dict(mode=mode,intervened=lean,lite=lite,
                spans=len(spans),secondary_batch_views=len(views),
                secondary_crop_paths=0 if lean else len(spans),
                s2_scope_executed=not lite)""")
    sub("                if same:\n", """                if lean:
                    # SCOPE already captured native CTC for this spatial view.
                    # Never call S2/R3/AR on a local crop in this branch.
                    raw=[LT.greedy_ctc(z0,self.chars)]
                    raw.extend(t for t,_,_ in beam_events(np.log(AX.normalized_probs(z0,self.chars)),sp,beam_width=6,topk=5,nbest=3))
                    parts.append((crop,[z0,None,None],list(dict.fromkeys(raw))))
                    continue
                if same:
""")
    sub("            if len(spans)>1:\n                def stitch", "            if len(spans)>1 and not lean:\n                def stitch")
    sub("                    for k,z in enumerate(zs):\n                        masses=", """                    for k,z in enumerate(zs):
                        if z is None:
                            tables[k].append(None)
                            continue
                        masses=""")
    sub("                    tables[3].append(ar_masses(local_c,self.w,crop,observed))",
        "                    tables[3].append(None if lean else ar_masses(local_c,self.w,crop,observed))")
    return source

def install_spatial(Adaptive, derived):
    assert hashlib.sha256(derived.encode()).hexdigest()==EXPECTED_DERIVED_SHA, 'Derived backend differs from previously measured source'
    source=patch_backend(derived)
    env=Adaptive._batch_evidence.__globals__
    # Execute only the replacement method in the original runtime namespace.
    import ast
    node=ast.parse(source).body[0].body[0]
    code=compile(ast.Module(body=[node],type_ignores=[]),'spatial_native_backend.py','exec')
    local={}
    exec(code,env,local)
    Adaptive._batch_evidence=local['_batch_evidence']
    return source
