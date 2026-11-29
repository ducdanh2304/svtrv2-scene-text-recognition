"""Paper-style schematic of the exact trained A1+A2+A3 adapter pipeline.

Feature heatmaps come from adapter_feature_maps_channel.npz captured with the
audited checkpoint. They are feature magnitudes, not reconstructed text pixels.
"""
from pathlib import Path
import json
import sys
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from matplotlib import colormaps

HERE=Path(__file__).parent
sys.path.insert(0,str(HERE))
sys.path.insert(0,str(HERE/'vendor'))
from motion_blur_aug_source import MotionBlurAug

W,H=3000,1688
BG='#f7f9fc';PANEL='#ffffff';INK='#152a43';MUTED='#607184';EDGE='#c8d3df'
BLUE='#2856a3';BLUE_BG='#e2ebfb';GRAY='#e8edf2';ORANGE='#bb642b';ORANGE_BG='#ffeddc'
TEAL='#087f8c';TEAL_BG='#d9f2f1';RED='#bc5734';RED_BG='#fff0e7'
FONT='/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf'
BOLD='/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf'

def ft(size,bold=False):return ImageFont.truetype(BOLD if bold else FONT,size)
def center(d,x,y,s,size=28,color=INK,bold=False):
    font=ft(size,bold);bb=d.textbbox((0,0),s,font=font)
    d.text((x-(bb[2]-bb[0])/2,y),s,font=font,fill=color)
def box(d,xy,fill,outline=EDGE,r=20,width=2):
    d.rounded_rectangle(xy,radius=r,fill=fill,outline=outline,width=width)
def arrow(d,a,b,color=MUTED,width=5,head=16):
    d.line([a,b],fill=color,width=width)
    v=np.asarray(b,dtype=float)-np.asarray(a,dtype=float);v=v/np.linalg.norm(v)
    o=np.asarray([-v[1],v[0]])
    tip=np.asarray(b,dtype=float)
    p1=tip-head*v+head*.55*o;p2=tip-head*v-head*.55*o
    d.polygon([tuple(tip),tuple(p1),tuple(p2)],fill=color)
def image_fit(im,width,height):
    scale=min(width/im.width,height/im.height)
    return im.resize((round(im.width*scale),round(im.height*scale)),Image.Resampling.BICUBIC)
def paste_center(canvas,im,rect):
    x0,y0,x1,y1=rect
    x=round((x0+x1-im.width)/2);y=round((y0+y1-im.height)/2)
    canvas.paste(im,(x,y))
def heat(arr,max_value=None):
    v=np.asarray(arr,dtype=float)
    maximum=float(v.max() if max_value is None else max_value)
    rgb=(colormaps['magma'](np.clip(v/max(maximum,1e-8),0,1))[...,:3]*255).astype('uint8')
    return Image.fromarray(rgb,'RGB')
def grid_icon(d,x,y,color):
    for off in (10,5,0):
        d.rectangle((x+off,y-off,x+off+90,y-off+56),fill=color,outline='#718199',width=2)
        for j in range(1,4):d.line((x+off+j*22,y-off,x+off+j*22,y-off+56),fill='#a9b6c6',width=1)
        for j in range(1,2):d.line((x+off,y-off+j*28,x+off+90,y-off+j*28),fill='#a9b6c6',width=1)

def main():
    maps=np.load(HERE/'adapter_feature_maps_channel.npz')
    audit=json.loads((HERE/'adapter_feature_maps_channel_audit.json').read_text())
    original=Image.open(HERE/'examples_source/101_2.png').convert('RGB')
    blurred=Image.fromarray(MotionBlurAug(p=1).blur(np.asarray(original),.31765*original.height,120))
    assert audit['predictions']['b0']['text']=='CHANNEA'
    assert audit['predictions']['a123']['text']=='CHANNEL'
    im=Image.new('RGB',(W,H),BG);d=ImageDraw.Draw(im)
    d.text((82,45),'Adapter A1+A2+A3: sửa tín hiệu sau mỗi Stage',font=ft(64,True),fill=INK)
    d.text((85,136),'SVTRv2-T/RCTC gốc được giữ nguyên; chỉ ba module màu cam học từ ảnh chữ có motion blur.',font=ft(31),fill=MUTED)

    # (a) Placement within the actual SVTRv2 architecture.
    box(d,(75,225,2925,710),PANEL,r=28)
    d.text((112,251),'(a) Vị trí đặt adapter trong luồng đọc chữ',font=ft(39,True),fill=BLUE)
    center(d,267,340,'Ảnh chữ mờ',27,INK,True)
    paste_center(im,image_fit(blurred,310,132),(112,385,422,535))
    blocks=[(490,700,'Patch',GRAY),(755,975,'Stage 1',GRAY),(1020,1160,'A1',ORANGE_BG),
            (1205,1425,'Stage 2',GRAY),(1470,1610,'A2',ORANGE_BG),
            (1655,1875,'Stage 3',GRAY),(1920,2060,'A3',ORANGE_BG),
            (2105,2385,'RCTC',BLUE_BG),(2455,2835,'CHANNEL',TEAL_BG)]
    for x0,x1,label,fill in blocks:
        box(d,(x0,410,x1,530),fill,r=18)
        center(d,(x0+x1)/2,446,label,30,TEAL if label=='CHANNEL' else INK,True)
    xs=[(422,490),(700,755),(975,1020),(1160,1205),(1425,1470),
        (1610,1655),(1875,1920),(2060,2105),(2385,2455)]
    for a,b in xs:arrow(d,(a+8,470),(b-8,470),width=4,head=12)
    for x,label in [(865,'128 × 10 × 28'),(1315,'256 × 5 × 28'),(1765,'256 × 5 × 28')]:
        center(d,x,566,label,22,MUTED)
    center(d,1090,552,'sửa',22,ORANGE,True);center(d,1540,552,'sửa',22,ORANGE,True)
    center(d,1990,552,'sửa',22,ORANGE,True)
    d.text((120,624),'Khối xám và RCTC: trọng số gốc khóa.  A1, A2, A3: phần train thêm, lần lượt 9.376 / 35.136 / 35.136 tham số.',font=ft(25),fill=MUTED)

    # (b) One adapter, with visualized F and F' and an explicit residual route.
    box(d,(75,760,1950,1570),PANEL,r=28)
    d.text((110,787),'(b) Phóng to bên trong một adapter',font=ft(39,True),fill=BLUE)
    d.text((112,850),'Cùng cấu trúc ở A1, A2 và A3; hình feature dưới đây lấy thật tại A1.',font=ft(26),fill=MUTED)
    bef=heat(maps['A1_before_mean_abs']);aft=heat(maps['A1_after_mean_abs'],
        max_value=max(float(maps['A1_before_mean_abs'].max()),float(maps['A1_after_mean_abs'].max())))
    common_max=max(float(maps['A1_before_mean_abs'].max()),float(maps['A1_after_mean_abs'].max()))
    bef=heat(maps['A1_before_mean_abs'],common_max)
    for arr,x0,x1,label in [(bef,120,330,'F gốc'),(aft,1700,1910,"F' sau sửa")]:
        box(d,(x0,960,x1,1150),GRAY,r=12)
        paste_center(im,arr.resize((x1-x0-18,145),Image.Resampling.NEAREST),(x0+9,971,x1-9,1116))
        center(d,(x0+x1)/2,1173,label,23,INK,True)
    steps=[(400,530,'Chuẩn\nhóa',GRAY),(600,780,'Lọc ngang\n1 × 5',ORANGE_BG),
           (850,1000,'Nén kênh\n1 × 1',ORANGE_BG),(1070,1200,'GELU',ORANGE_BG),
           (1270,1435,'Mở kênh\n1 × 1',ORANGE_BG)]
    for x0,x1,label,fill in steps:
        box(d,(x0,982,x1,1115),fill,r=17)
        parts=label.split('\n')
        for k,part in enumerate(parts):center(d,(x0+x1)/2,1001+k*40,part,22,INK,k==0)
    chain=[(330,400),(530,600),(780,850),(1000,1070),(1200,1270),(1435,1537)]
    for a,b in chain:arrow(d,(a+8,1048),(b-8,1048),head=13)
    center(d,1500,956,'ΔF',23,ORANGE,True)
    d.ellipse((1537,1001,1629,1093),fill=ORANGE_BG,outline=ORANGE,width=3)
    center(d,1583,1011,'+',45,ORANGE,True)
    arrow(d,(1630,1048),(1692,1048),head=13)
    d.line((225,1151,225,1344,1583,1344,1583,1095),fill=BLUE,width=5,joint='curve')
    arrow(d,(1583,1190),(1583,1095),color=BLUE,width=5,head=14)
    center(d,884,1361,'Đường giữ F gốc: cộng lại sau khi tính phần sửa ΔF',27,BLUE,True)
    d.text((120,1452),'F\' = F + ΔF. Lớp “mở kênh” khởi tạo bằng 0 nên lúc mới gắn vào, adapter chưa đổi dự đoán B0.',font=ft(26),fill=INK)
    d.text((120,1506),'Màu trên hai bản đồ feature dùng cùng thang; đây là độ lớn tín hiệu, không phải ảnh chữ được phục hồi.',font=ft(22),fill=MUTED)

    # (c) Real example and real feature-difference maps.
    box(d,(1980,760,2925,1570),PANEL,r=28)
    d.text((2012,787),'(c) Một ca suy luận thật',font=ft(39,True),fill=BLUE)
    center(d,2225,855,'Ảnh gốc',25,MUTED,True)
    center(d,2690,855,'Blur 120°',25,MUTED,True)
    paste_center(im,image_fit(original,390,155),(2025,896,2425,1062))
    paste_center(im,image_fit(blurred,390,155),(2490,896,2880,1062))
    center(d,2450,1082,'Nhãn thật: CHANNEL',29,INK,True)
    box(d,(2030,1145,2422,1260),RED_BG,r=15)
    box(d,(2490,1145,2880,1260),TEAL_BG,r=15)
    center(d,2226,1168,'B0: CHANNEA',28,RED,True)
    center(d,2685,1168,'A1+A2+A3: CHANNEL',25,TEAL,True)
    center(d,2450,1295,'Bản đồ |ΔF| thật tại từng adapter',25,INK,True)
    for j,key in enumerate(['A1','A2','A3']):
        x0=2030+j*285;x1=x0+260
        arr=heat(maps[f'{key}_delta_mean_abs'])
        paste_center(im,arr.resize((250,108),Image.Resampling.NEAREST),(x0,1350,x1,1458))
        ratio=audit['feature_stats'][key]['relative_l2_delta']*100
        center(d,(x0+x1)/2,1476,f'{key}: {ratio:.1f}%',21,MUTED)
    center(d,2450,1522,'Tỉ lệ = ||ΔF|| / ||F||; mỗi map tự chuẩn hóa màu.',19,MUTED)

    d.text((83,1618),'Nguồn: OpenOCR SVTRv2-T/RCTC + checkpoint adapter của Danh; crop IIIT5K test/101_2.png. Ví dụ được chọn, blur minh họa cố định.',font=ft(21),fill=MUTED)
    im.save(HERE/'08_adapter_paper_style_explained.png',optimize=True)

if __name__=='__main__':main()
