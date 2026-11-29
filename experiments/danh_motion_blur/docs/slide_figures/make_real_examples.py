"""Real IIIT5K crops with illustrative motion blur from the team's source.

The selected images and labels are from IIIT5K testdata.mat in the public
prathmeshzade/iiit5k-words Kaggle mirror. Blur strengths are fixed for visual
demonstration and are not claimed to be the team's exact test conditions.
"""
from pathlib import Path
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFont

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE / 'vendor'))
from motion_blur_aug_source import MotionBlurAug

EXAMPLES = [('1002_1.png','PRIVATE'),('1002_2.png','PARKING'),
            ('101_2.png','CHANNEL'),('101_3.png','UNIVERSAL')]
WIDTH, HEIGHT = 2560, 1440
BG = '#f7f9fc'; NAVY = '#142944'; MUTED = '#5b6b7c'
TEAL = '#087f8c'; BLUE = '#2555a3'; LIGHT = '#e1eafb'
FONT = '/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf'
FONT_BOLD = '/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf'


def f(size, bold=False):
    return ImageFont.truetype(FONT_BOLD if bold else FONT, size)


def center_text(draw, xy, message, font, fill):
    x, y = xy
    bb = draw.textbbox((0,0), message, font=font)
    draw.text((x-(bb[2]-bb[0])/2,y), message, font=font, fill=fill)


def fit_image(im, max_w, max_h):
    scale = min(max_w/im.width, max_h/im.height)
    return im.resize((max(1,round(im.width*scale)), max(1,round(im.height*scale))),Image.Resampling.BICUBIC)


def main():
    out=Image.new('RGB',(WIDTH,HEIGHT),BG)
    d=ImageDraw.Draw(out)
    d.text((90,66),'Ảnh thật IIIT5K: chữ thay đổi ra sao khi bị motion blur?',font=f(55,True),fill=NAVY)
    d.text((92,145),'Bốn crop test thật; ảnh mờ được sinh lại bằng hàm MotionBlurAug trong repo của nhóm.',font=f(31),fill=MUTED)
    left=365; col_w=525; top=310; row_h=225
    headers=[('Ảnh gốc','không thêm blur'),('Mờ nhẹ','độ dài 0,08H; góc 10°'),('Mờ vừa','độ dài 0,18H; góc 65°'),('Mờ mạnh','độ dài 0,318H; góc 120°')]
    for j,(title,detail) in enumerate(headers):
        cx=left+j*col_w+col_w/2
        center_text(d,(cx,242),title,f(34,True),BLUE)
        center_text(d,(cx,285),detail,f(22),MUTED)
    for r,(name,label) in enumerate(EXAMPLES):
            raw=Image.open(HERE/'examples_source'/name).convert('RGB')
            d.rounded_rectangle((350,top+r*row_h,2510,top+(r+1)*row_h-16),radius=25,fill='white')
            d.text((40,top+r*row_h+46),label,font=f(29,True),fill=NAVY)
            d.text((40,top+r*row_h+90),name,font=f(22),fill=MUTED)
            arr=np.asarray(raw)
            # Use precisely the repository's kernel and filter2D implementation.
            variants=[raw]
            for frac,angle in [(.08,10),(.18,65),(.31765,120)]:
                variants.append(Image.fromarray(MotionBlurAug(p=1).blur(arr,frac*raw.height,angle)))
            for j,im in enumerate(variants):
                display=fit_image(im,475,157)
                cx=left+j*col_w+col_w/2
                x=round(cx-display.width/2);y=top+r*row_h+26+round((157-display.height)/2)
                out.paste(display,(x,y))
    d.rounded_rectangle((90,1240,2470,1350),radius=21,fill=LIGHT)
    d.text((120,1261),'Đây là ảnh đầu vào thật + blur minh họa; chưa phải dự đoán của B0/S2 trên từng crop.',font=f(31,True),fill=NAVY)
    d.text((95,1380),'Nguồn ảnh: IIIT5K test; nguồn blur: EXP-001/code/motion_blur_aug.py. Góc và độ dài cố định để dễ nhìn, khác protocol test chính thức.',font=f(20),fill=MUTED)
    out.save(HERE/'06_iiit5k_real_crops_blur.png',optimize=True)


if __name__=='__main__':main()
