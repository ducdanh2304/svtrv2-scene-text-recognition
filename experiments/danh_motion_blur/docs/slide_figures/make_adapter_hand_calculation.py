"""A slide-ready expanded adapter diagram with a fully worked toy calculation.

The heatmaps in the upper panel are genuine A1 features captured from the
audited A1+A2+A3 checkpoint. The scalar weights and 5-cell feature vector in
the lower panel are explicitly invented for teaching; they are not checkpoint
values or a model prediction.
"""
from pathlib import Path
from math import erf,sqrt
import json
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from matplotlib import colormaps

HERE=Path(__file__).parent
W,H=3200,1800
BG='#f7f9fc';INK='#152a43';MUTED='#5e7083';EDGE='#c8d4e0'
BLUE='#2856a3';BLUE_LIGHT='#e2ebfb';GRAY='#e8edf2'
ORANGE='#bb642b';ORANGE_LIGHT='#ffeddc';TEAL='#087f8c';TEAL_LIGHT='#d9f2f1'
FONT='/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf'
BOLD='/usr/share/fonts/truetype/noto/NotoSans-Bold.ttf'

def ft(size,bold=False):return ImageFont.truetype(BOLD if bold else FONT,size)
def box(d,rect,fill='white',outline=EDGE,r=22):
    d.rounded_rectangle(rect,radius=r,fill=fill,outline=outline,width=2)
def text(d,x,y,msg,size=28,color=INK,bold=False):
    d.text((x,y),msg,font=ft(size,bold),fill=color)
def center(d,x,y,msg,size=28,color=INK,bold=False):
    f=ft(size,bold);b=d.textbbox((0,0),msg,font=f)
    d.text((x-(b[2]-b[0])/2,y),msg,font=f,fill=color)
def arrow(d,a,b,color=MUTED,width=5):
    d.line([a,b],fill=color,width=width)
    dx,dy=b[0]-a[0],b[1]-a[1];n=(dx*dx+dy*dy)**.5
    ux,uy=dx/n,dy/n;px,py=-uy,ux
    d.polygon([b,(b[0]-19*ux+9*px,b[1]-19*uy+9*py),
                 (b[0]-19*ux-9*px,b[1]-19*uy-9*py)],fill=color)
def heatmap(array,maximum):
    x=np.clip(np.asarray(array,dtype=float)/maximum,0,1)
    rgb=(colormaps['magma'](x)[...,:3]*255).astype('uint8')
    return Image.fromarray(rgb,'RGB').resize((270,126),Image.Resampling.NEAREST)
def card(d,x0,x1,y0,y1,num,title,body,fill='white',result=None):
    box(d,(x0,y0,x1,y1),fill,r=24)
    d.ellipse((x0+22,y0+20,x0+80,y0+78),fill=BLUE)
    center(d,x0+51,y0+31,str(num),28,'white',True)
    text(d,x0+98,y0+25,title,33,INK,True)
    for j,line in enumerate(body):
        text(d,x0+35,y0+94+j*39,line,27,INK)
    if result:
        box(d,(x0+30,y1-66,x1-30,y1-20),TEAL_LIGHT,outline=TEAL,r=12)
        center(d,(x0+x1)/2,y1-58,result,28,TEAL,True)

def main():
    # Work every toy arithmetic step from explicitly declared inputs.
    F=np.array([0.,0.,4.,0.,0.]);mu=float(F.mean())
    var=float(np.mean((F-mu)**2));sigma=sqrt(var)
    Z=(F-mu)/sigma
    k=np.array([0.,.25,.5,.25,0.]);u=float(np.dot(k,Z))
    v=.5*u;phi=.5*(1+erf(v/sqrt(2)));g=v*phi
    delta=.4*g;out=F[2]+delta
    assert np.allclose(Z,[-.5,-.5,2,-.5,-.5])
    assert abs(mu-.8)<1e-9 and abs(var-2.56)<1e-9 and abs(u-.75)<1e-9
    audit={'toy_only':True,'F':F.tolist(),'groupnorm_assumptions':{'gamma':1,'beta':0,'epsilon_ignored':True},
           'mean':mu,'variance':var,'std':sigma,'normalized':Z.tolist(),
           'depthwise_kernel':k.tolist(),'depthwise_bias':0,'depthwise_center':u,
           'down_weight':.5,'down_bias':0,'down_result':v,
           'normal_cdf_at_down_result':phi,'gelu_result':g,
           'up_weight':.4,'up_bias':0,'delta_center':delta,'output_center':out}
    (HERE/'adapter_toy_arithmetic_audit.json').write_text(json.dumps(audit,indent=2))

    maps=np.load(HERE/'adapter_feature_maps_channel.npz')
    a=maps['A1_before_mean_abs'];b=maps['A1_after_mean_abs']
    maximum=max(float(a.max()),float(b.max()))
    im=Image.new('RGB',(W,H),BG);d=ImageDraw.Draw(im)
    text(d,78,42,'Một ô feature đi qua adapter: tính từng bước',63,INK,True)
    text(d,80,135,'Phần trên: kiến trúc và feature thật. Phần dưới: bài tính minh họa bằng số dễ kiểm tra.',30,MUTED)

    # Expanded version of panel (b) in Figure 08.
    box(d,(70,225,3130,800),outline=EDGE,r=28)
    text(d,105,250,'(a) Phóng to adapter A1 (A2/A3 có cùng cấu trúc)',43,BLUE,True)
    text(d,107,325,"F và F' ở A1 là tensor 1×128×10×28; hai ảnh màu lấy trung bình độ lớn qua 128 kênh, cùng thang màu.",27,MUTED)
    box(d,(115,405,410,605),GRAY,r=12)
    im.paste(heatmap(a,maximum),(128,425));center(d,263,614,'F gốc',27,INK,True)
    modules=[(500,735,'Chuẩn hóa',GRAY),(825,1155,'Lọc ngang 1 × 5',ORANGE_LIGHT),
             (1245,1515,'Nén kênh 1 × 1',ORANGE_LIGHT),(1605,1800,'GELU',ORANGE_LIGHT),
             (1890,2170,'Mở kênh 1 × 1',ORANGE_LIGHT)]
    for x0,x1,label,fill in modules:
        box(d,(x0,432,x1,568),fill,r=18)
        center(d,(x0+x1)/2,473,label,27,INK,True)
    for x0,x1 in [(410,500),(735,825),(1155,1245),(1515,1605),(1800,1890),(2170,2240)]:
        arrow(d,(x0+9,500),(x1-9,500))
    center(d,2205,416,'ΔF',25,ORANGE,True)
    d.ellipse((2240,451,2340,551),fill=ORANGE_LIGHT,outline=ORANGE,width=3)
    center(d,2290,462,'+',48,ORANGE,True)
    arrow(d,(2340,500),(2410,500))
    box(d,(2410,405,2715,605),GRAY,r=12)
    im.paste(heatmap(b,maximum),(2427,425));center(d,2562,614,"F' sau sửa",27,INK,True)
    d.line((262,605,262,696,2290,696,2290,552),fill=BLUE,width=5)
    arrow(d,(2290,635),(2290,552),BLUE)
    center(d,1275,704,'Đường giữ F gốc: cộng phần sửa vào feature ban đầu',28,BLUE,True)
    text(d,2750,450,"F' = F + ΔF",30,TEAL,True)
    text(d,2750,508,'Lúc mới gắn:',24,MUTED)
    text(d,2750,547,'ΔF = 0',27,TEAL,True)
    text(d,110,749,'Các hình feature không phải ảnh chữ được phục hồi. Giá trị trong bài tính bên dưới là một ví dụ giả lập độc lập.',24,MUTED)

    # Fully explicit toy calculation.
    box(d,(70,835,3130,1690),outline=EDGE,r=28)
    text(d,105,858,'(b) Bài tính tay tại vị trí giữa của 5 ô feature',43,BLUE,True)
    text(d,107,915,"F và F' là cả tensor; ở đây chỉ lấy 5 ô của 1 kênh, rồi tính giá trị ô giữa.",27,INK)
    text(d,107,953,'k = [0; 0,25; 0,5; 0,25; 0] là trọng số lọc do mình đặt cho ví dụ; trọng số thật được học khi train.',25,ORANGE)
    positions=[(100,1080),(1110,2090),(2120,3100)]
    y1,y2=995,1320
    card(d,*positions[0],y1,y2,1,'Một hàng F và chuẩn hóa',[
        'F = [0; 0; 4; 0; 0]',
        'μ = 4 ÷ 5 = 0,8',
        'σ² = [4×0,8² + 3,2²] ÷ 5 = 2,56',
        'σ = 1,6;  Z = (F - μ) ÷ σ'],result='Z = [-0,5; -0,5; 2; -0,5; -0,5]')
    card(d,*positions[1],y1,y2,2,'Lọc ngang bằng trọng số k',[
        'U = 0×(-0,5) + 0,25×(-0,5)',
        '    + 0,5×2 + 0,25×(-0,5)',
        '    + 0×(-0,5)',
        'U = 0 - 0,125 + 1 - 0,125 + 0'],result='U = 0,75')
    card(d,*positions[2],y1,y2,3,'Nén kênh',[
        'Một nhánh minh họa có trọng số 0,5.',
        'V = 0,5 × U + bias',
        'V = 0,5 × 0,75 + 0'],result='V = 0,375')
    y1b,y2b=1350,1660
    card(d,*positions[0],y1b,y2b,4,'Qua hàm GELU',[
        'GELU(V) = V × Φ(V)',
        'Tra máy: Φ(0,375) ~ 0,64617',
        'G = 0,375 × 0,64617'],result=f'G ~ {g:.5f}'.replace('.',','))
    card(d,*positions[1],y1b,y2b,5,'Mở kênh: tạo phần sửa',[
        'Trọng số mở kênh minh họa: 0,4.',
        'ΔF = 0,4 × G + bias',
        'ΔF = 0,4 × 0,24231 + 0'],result=f'ΔF ~ {delta:.5f}'.replace('.',','))
    card(d,*positions[2],y1b,y2b,6,'Cộng vào ô gốc',[
        "F' là cả tensor, cùng kích thước F.",
        "Ô giữa: F' = F gốc + ΔF",
        "Ô giữa: 4 + 0,09692"],fill=TEAL_LIGHT,
        result=f'Chỉ ô giữa F\' ~ {out:.5f}'.replace('.',','))

    text(d,80,1732,'Chú ý: hệ số đặt để minh họa, không lấy từ checkpoint. A1 thật có 128 kênh và nén còn 32; A2/A3 có 256 kênh và nén còn 64.',24,MUTED)
    im.save(HERE/'09_adapter_manual_calculation.png',optimize=True)

if __name__=='__main__':main()
