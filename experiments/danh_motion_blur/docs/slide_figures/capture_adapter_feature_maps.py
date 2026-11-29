"""Capture real feature changes made by the three trained adapters.

Requires the audited exported weights and pinned OpenOCR checkout from the
Danh inference README. The output is a small derived visualization artifact,
not a model checkpoint.
"""
from pathlib import Path
import argparse
import json
import sys
import numpy as np
from PIL import Image
import torch

HERE=Path(__file__).parent
sys.path.insert(0,str(HERE))
sys.path.insert(0,str(HERE/'vendor'))
from motion_blur_aug_source import MotionBlurAug


def as_map(tensor,sz):
    if tensor.ndim==3:
        b,n,c=tensor.shape
        assert b==1 and n==sz[0]*sz[1]
        tensor=tensor.transpose(1,2).reshape(b,c,*sz)
    assert tensor.ndim==4 and tensor.shape[0]==1
    return tensor


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--inference-code',type=Path,default=HERE.parent.parent/'inference')
    ap.add_argument('--model-dir',type=Path,default=HERE/'models')
    ap.add_argument('--openocr-root',type=Path,default=HERE/'OpenOCR')
    args=ap.parse_args()
    sys.path.insert(0,str(args.inference_code.resolve()))
    from model import load_pipeline
    torch.set_num_threads(4)
    base=load_pipeline('b0',args.model_dir,args.openocr_root,'cpu')
    adapted=load_pipeline('a123',args.model_dir,args.openocr_root,'cpu')
    original=Image.open(HERE/'examples_source/101_2.png').convert('RGB')
    blurred=Image.fromarray(MotionBlurAug(p=1).blur(np.asarray(original),.31765*original.height,120))
    capture={}
    for key,adapter in adapted.model.adapters.items():
        def pre(_module,args,key=key):capture[key+'_before']=(args[0].detach().clone(),tuple(args[1]))
        def post(_module,_args,output,key=key):capture[key+'_after']=output.detach().clone()
        adapter.register_forward_pre_hook(pre)
        adapter.register_forward_hook(post)
    b0=base.predict_crop(blurred)
    a123=adapted.predict_crop(blurred)
    arrays={};stats={}
    for key in ['0','1','2']:
        before,sz=capture[key+'_before'];after=capture[key+'_after']
        before=as_map(before,sz);after=as_map(after,sz)
        delta=after-before
        arrays[f'A{int(key)+1}_before_mean_abs']=before.abs().mean(dim=1).squeeze(0).numpy()
        arrays[f'A{int(key)+1}_after_mean_abs']=after.abs().mean(dim=1).squeeze(0).numpy()
        arrays[f'A{int(key)+1}_delta_mean_abs']=delta.abs().mean(dim=1).squeeze(0).numpy()
        stats[f'A{int(key)+1}']={'shape':list(before.shape),'relative_l2_delta':float(delta.norm()/before.norm())}
    np.savez_compressed(HERE/'adapter_feature_maps_channel.npz',**arrays)
    audit={'image':'IIIT5K test/101_2.png','ground_truth':'CHANNEL',
           'blur':{'length_frac':.31765,'angle_deg':120},
           'checkpoint_sha256':json.loads((args.model_dir/'manifest.json').read_text())['export_sha256'],
           'predictions':{'b0':b0,'a123':a123},'feature_stats':stats,
           'map_definition':'mean absolute activation over channels; delta = adapter output - input'}
    (HERE/'adapter_feature_maps_channel_audit.json').write_text(json.dumps(audit,indent=2,ensure_ascii=False))
    print(json.dumps({'predictions':audit['predictions'],'feature_stats':stats},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
