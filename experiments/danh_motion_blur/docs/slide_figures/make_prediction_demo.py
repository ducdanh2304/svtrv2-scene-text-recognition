"""Create a slide figure from four audited, actually computed OCR predictions."""
from pathlib import Path
import json
import sys
import numpy as np
from PIL import Image,ImageDraw,ImageFont

HERE=Path(__file__).parent
sys.path.insert(0,str(HERE/'vendor'))
from motion_blur_aug_source import MotionBlurAug

FONT='/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf'
BOLD='/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf'
BG='#f7f9fc';NAVY='#142944';MUTED='#5b6b7c';BLUE='#2555a3'
TEAL='#087f8c';TEAL_BG='#d9f2f1';ORANGE='#bc6429';ORANGE_BG='#fff0df'

def font(size,bold=False):return ImageFont.truetype(BOLD if bold else FONT,size)
def center(draw,x,y,text,ft,color):
    bb=draw.textbbox((0,0),text,font=ft)
    draw.text((x-(bb[2]-bb[0])/2,y),text,font=ft,fill=color)
def resize(im,w,h):
    scale=min(w/im.width,h/im.height)
    return im.resize((round(im.width*scale),round(im.height*scale)),Image.Resampling.BICUBIC)

def main():
    rows=json.loads((HERE/'selected_demo_predictions.json').read_text())
    W,H=2560,1440
    out=Image.new('RGB',(W,H),BG);d=ImageDraw.Draw(out)
    d.text((75,49),'Dự đoán thật: S2 sửa đúng 3 ví dụ, nhưng làm sai 1 ví dụ',font=font(51,True),fill=NAVY)
    d.text((78,121),'4 crop IIIT5K được chọn để minh họa; cùng ảnh gốc và cùng phép motion blur cho cả ba model.',font=font(29),fill=MUTED)
    cols=[(50,260,'Nhãn thật'),(290,740,'Ảnh gốc'),(770,1220,'Ảnh motion blur'),
          (1250,1660,'B0 gốc'),(1680,2080,'S2_AUG'),(2100,2510,'A1+A2+A3')]
    for x0,x1,label in cols:center(d,(x0+x1)/2,216,label,font(30,True),BLUE)
    for i,row in enumerate(rows):
        y=270+i*260
        d.rounded_rectangle((50,y,2510,y+240),radius=22,fill='white')
        name=row['filename'];truth=row['truth']
        d.text((70,y+64),truth,font=font(30,True),fill=NAVY)
        d.text((70,y+113),name,font=font(22),fill=MUTED)
        raw=Image.open(HERE/'examples_source'/name).convert('RGB')
        blurred=Image.fromarray(MotionBlurAug(p=1).blur(np.asarray(raw),.31765*raw.height,120))
        for image,(x0,x1,_) in zip([raw,blurred],cols[1:3]):
            small=resize(image,410,150)
            out.paste(small,(round((x0+x1-small.width)/2),y+20+round((150-small.height)/2)))
        original=row['predictions']['original']
        assert all(v['text']==truth for v in original.values()),name
        center(d,515,y+183,'B0 / S2 / A123: đúng',font(20),TEAL)
        d.text((782,y+183),'Kernel 0,318H · 120°',font=font(20),fill=MUTED)
        blur_pred=row['predictions']['illustrative_strong']
        for variant,(x0,x1,_) in zip(['b0','s2_aug','a123'],cols[3:]):
            pred=blur_pred[variant]['text'];correct=pred==truth
            fill=TEAL_BG if correct else ORANGE_BG
            color=TEAL if correct else ORANGE
            d.rounded_rectangle((x0+10,y+45,x1-10,y+173),radius=18,fill=fill)
            size=31 if len(pred)<=10 else 24
            center(d,(x0+x1)/2,y+67,pred,font(size,True),color)
            center(d,(x0+x1)/2,y+188,'ĐÚNG' if correct else 'SAI',font(21,True),color)
    d.text((74,1331),'Đây là ca minh họa được chọn, không phải tỷ lệ thắng/thua của tập test. Mức blur ở đây cố định để nhìn rõ khác biệt.',font=font(24),fill=NAVY)
    d.text((74,1380),'Nguồn: IIIT5K test; checkpoint B0/S2/A123 đã kiểm SHA; suy luận bằng API của Danh. Bảng dự đoán và script kèm trong thư mục.',font=font(21),fill=MUTED)
    out.save(HERE/'07_real_ocr_predictions.png',optimize=True)

if __name__=='__main__':main()
