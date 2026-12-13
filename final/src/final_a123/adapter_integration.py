"""A123 drop-in for the exact final runtime. Preserve the original StageAdapters hooks."""
from pathlib import Path
import hashlib,json

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def build_adapter(system, m, root):
    import torch
    import longtext_final as LT
    import unified_router as UNI
    from str_e2e.backends.motion import MotionBackend, MOTION_SOURCE
    from str_e2e.backends.joint import raw_ctc
    source_hashes={'model.py': '137a63aceed97aabd3e2e13de8d7ab006c0b7dfa4f7b7a75abf536ccb6286538',
                   'configs/inference.yml':'4c153e17372e2128e1831ea230420f349ac99c1a264e0957834927706b4619b6'}
    for name,h in source_hashes.items():
        assert sha(MOTION_SOURCE.parent/name)==h, ('Motion source differs from audited Git',name)
    manifest=json.loads((root/'release_manifest.json').read_text())
    entries={Path(a['path']).resolve() if Path(a['path']).is_absolute() else (root/a['path']).resolve():a for group in manifest['model_assets_not_uploaded'].values() for a in group}
    md=Path(system.assets['motion_model_dir']).resolve(); hashes={}
    expected={
        'b0_rctc_state.pt': (20571418,'25d8cf625559fe1e8178d075096c237e84576836c998ec92efc2e5655e89bbe2'),
        'adapter_a123_state.pt': (326146,'f9749884dc1031084cf991698ac3a766493f871b16888d1b0c2a8407c619f115'),
        's2_aug_state.pt': (20571234,'2dcecb13c737219d7a9c11d0de2b4744da546737c92de59936a4e75df938278c'),
    }
    for name in ('b0_rctc_state.pt','adapter_a123_state.pt','s2_aug_state.pt'):
        p=md/name; e=entries[p]; h=sha(p)
        assert (p.stat().st_size,h)==(e['size'],e['sha256'])==expected[name], ('checkpoint mismatch',p)
        hashes[name]=h
    motion=MotionBackend(openocr_repo=system.assets['openocr_repo'],motion_model_dir=md,device=system.device,variant='a123')
    wrapped=motion.pipe.model
    assert type(wrapped).__name__=='StageAdapters' and list(wrapped.adapters.keys())==['0','1','2']
    assert len(wrapped._handles)==3 and not any(p.requires_grad for p in wrapped.parameters())
    assert sum(p.numel() for p in wrapped.adapters.parameters())==79648
    assert any(torch.count_nonzero(a.up.weight).item()>0 for a in wrapped.adapters.values())
    assert list(motion.pipe.decoder.character)==m.chars
    # Hooks live on base.encoder.stages; CTCNet reuses the SAME encoder object.
    # Keep wrapped (and the trained adapters) alive via the MotionBackend.
    net=LT.CTCNet(wrapped.base).eval().requires_grad_(False)
    assert net.encoder is wrapped.base.encoder
    rec=UNI.UnifiedRecognizer(net,m.chars,device=system.device,batch_size=2)
    assert rec.base.net is net
    count=[0,0,0]
    def hook(i):
        def f(_m,_a,_o):count[i]+=1
        return f
    handles=[wrapped.adapters[str(i)].register_forward_hook(hook(i)) for i in range(3)]
    try:
        with torch.inference_mode():
            raw_ctc(wrapped,net,torch.randn(1,3,32,192,device=motion.pipe.device),m.chars)
        assert count==[2,2,2],count
    finally:
        for h in handles:h.remove()
    return (motion,net,rec),dict(checkpoints=hashes,source_hashes=source_hashes,adapter_parameters=79648,raw_ctc_hook_counts=count,raw_ctc_parity=True)

def verify_paths(m, bundle, images):
    import torch
    from str_e2e.backends.efficient_vision import batch_s2, stats_dict
    from str_e2e.backends.joint import raw_ctc
    wrapped=bundle[0].pipe.model
    counts=[0,0,0]; handles=[]
    def hook(i):
        def f(_m,_a,_o):counts[i]+=1
        return f
    for i in range(3):handles.append(wrapped.adapters[str(i)].register_forward_hook(hook(i)))
    result=[]
    def check(name,fn):
        before=counts.copy();fn();delta=[a-b for a,b in zip(counts,before)]
        assert min(delta)>0 and len(set(delta))==1,(name,delta)
        result.append(dict(path=name,hook_counts=delta))
    try:
        with torch.inference_mode():
            for im in images:
                check('real_image_raw_ctc_parity',lambda:raw_ctc(wrapped,bundle[1],bundle[0].pipe.preprocess(im),m.chars))
                check('full_image_prediction',lambda:m.motion.predict(im))
                check('raw_ctc_microbatch',lambda:batch_s2(m,[im],stats_dict()))
                check('spatial_recognizer',lambda:m.scope.scope.predict_image(im,m.s2rec))
    finally:
        for h in handles:h.remove()
    return result
