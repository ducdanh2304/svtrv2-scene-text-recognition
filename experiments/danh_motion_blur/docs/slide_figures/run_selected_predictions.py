"""Run audited B0, S2_AUG and A1+A2+A3 on four selected IIIT5K crops.

Outputs only the four selected examples for a qualitative slide. These examples
are illustrative and are not the benchmark accuracy measurement.
"""
from pathlib import Path
import argparse
import json
import sys
import numpy as np
from PIL import Image
import torch

HERE=Path(__file__).parent
sys.path.insert(0,str(HERE/'vendor'))
from motion_blur_aug_source import MotionBlurAug

SELECTED=[('100_2.png','GABBANA'),('1016_2.png','BANK'),
          ('101_2.png','CHANNEL'),('140_2.png','HERE')]

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--inference-code',type=Path,default=HERE.parent.parent/'inference')
    ap.add_argument('--model-dir',type=Path,default=HERE/'models')
    ap.add_argument('--openocr-root',type=Path,default=HERE/'OpenOCR')
    args=ap.parse_args()
    sys.path.insert(0,str(args.inference_code.resolve()))
    from model import load_pipeline
    torch.set_num_threads(4)
    models={v:load_pipeline(v,args.model_dir,args.openocr_root,'cpu')
            for v in ['b0','s2_aug','a123']}
    out=[]
    for name,truth in SELECTED:
        original=Image.open(HERE/'examples_source'/name).convert('RGB')
        blurred=Image.fromarray(MotionBlurAug(p=1).blur(np.asarray(original),.31765*original.height,120))
        predictions={condition:{variant:pipeline.predict_crop(image)
                      for variant,pipeline in models.items()}
                     for condition,image in [('original',original),('illustrative_strong',blurred)]}
        out.append({'filename':name,'truth':truth,'length_frac':.31765,
                    'angle_deg':120,'predictions':predictions})
    (HERE/'selected_demo_predictions.json').write_text(json.dumps(out,ensure_ascii=False,indent=2))
    for row in out:
        print(row['filename'],row['truth'],
              {k:v['text'] for k,v in row['predictions']['illustrative_strong'].items()})

if __name__=='__main__':main()
