"""Slide-ready figures from the published SVTRv2 repository, 2026-11-29.

Source: README.md and experiments/danh_motion_blur/evidence/final_accuracy_cer.csv
at commit dc512e90288394bd9c8c3f27944e8d546281ec52.
"""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image, ImageDraw, ImageFont

OUT = Path(__file__).parent
OUT.mkdir(exist_ok=True)
plt.rcParams.update({'font.family': 'Noto Sans', 'font.size': 13, 'savefig.facecolor': '#f7f9fc'})

BG = '#f7f9fc'; INK = '#13263f'; MUTED = '#5b6b7c'; LINE = '#b7c4d2'
TEAL = '#087f8c'; TEAL_LIGHT = '#d9f2f1'; BLUE = '#2555a3'; BLUE_LIGHT = '#e1eafb'
GRAY = '#e7ebf0'; ORANGE = '#c86d2c'; ORANGE_LIGHT = '#fff0df'


def canvas():
    fig, ax = plt.subplots(figsize=(16, 9), dpi=160)
    fig.patch.set_facecolor(BG); ax.set_facecolor(BG)
    ax.set_xlim(0, 16); ax.set_ylim(0, 9); ax.axis('off')
    return fig, ax


def box(ax, x, y, w, h, label, face=GRAY, edge=None, size=17, weight='medium', color=INK):
    p = FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.035,rounding_size=0.18',
                       linewidth=1.1, edgecolor=edge or face, facecolor=face)
    ax.add_patch(p)
    ax.text(x+w/2, y+h/2, label, ha='center', va='center', fontsize=size,
            fontweight=weight, color=color, linespacing=1.3)
    return p


def arrow(ax, start, end, color=MUTED, lw=2.2, style='-|>'):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle=style, mutation_scale=16,
                                 linewidth=lw, color=color, connectionstyle='arc3,rad=0'))


def heading(ax, title, subtitle):
    ax.text(.5, 8.47, title, fontsize=27, fontweight='bold', color=INK, va='center')
    ax.text(.5, 7.98, subtitle, fontsize=14, color=MUTED, va='center')


def footer(ax, text):
    ax.plot([.5, 15.5], [.58, .58], color=LINE, lw=1)
    ax.text(.5, .32, text, fontsize=10.5, color=MUTED, va='center')


def synthetic_word():
    font = ImageFont.truetype('/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf', 60)
    im = Image.new('RGB', (460, 118), 'white')
    ImageDraw.Draw(im).text((20, 8), 'MOTION', font=font, fill=(25, 40, 58))
    a = np.asarray(im, dtype=np.float32)
    width = 13; pad = np.pad(a, ((0, 0), (width//2, width//2), (0, 0)), mode='edge')
    blur = np.mean(np.stack([pad[:, k:k+a.shape[1]] for k in range(width)]), axis=0)
    return im, Image.fromarray(blur.astype('uint8'))


def s2_architecture():
    fig, ax = canvas()
    heading(ax, 'Danh: S2_AUG học đặc trưng chữ bị motion blur',
            'Train thêm Stage 2, Stage 3 và đầu đọc RCTC; không gắn adapter, không khử mờ pixel')
    im, blur = synthetic_word()
    ax.imshow(blur, extent=(.65, 3.10, 5.45, 6.55), aspect='auto')
    ax.text(1.88, 6.85, 'Crop chữ mờ', ha='center', fontsize=16, color=INK, fontweight='medium')
    ax.text(1.88, 5.20, 'Ảnh minh họa tổng hợp', ha='center', fontsize=11, color=MUTED)
    boxes = [
        (3.48, 'Patch\nembedding', GRAY, 'Giữ nguyên'),
        (5.50, 'Stage 1', GRAY, 'Giữ nguyên'),
        (7.35, 'Stage 2', TEAL_LIGHT, 'Train lại'),
        (9.20, 'Stage 3', TEAL_LIGHT, 'Train lại'),
        (11.05, 'FRM +\nRCTC', TEAL_LIGHT, 'Train lại'),
        (13.30, 'Chữ\ndự đoán', BLUE_LIGHT, 'Đầu ra'),
    ]
    widths = [1.58, 1.45, 1.45, 1.45, 1.72, 1.55]
    for (x, label, fill, status), w in zip(boxes, widths):
        box(ax, x, 5.52, w, 1.17, label, fill, size=16)
        ax.text(x+w/2, 5.24, status, ha='center', fontsize=11.5,
                color=TEAL if status=='Train lại' else MUTED)
    arrow(ax, (3.10, 6.10), (3.43, 6.10))
    for i in range(len(boxes)-1):
        x = boxes[i][0]+widths[i]; x2=boxes[i+1][0]
        arrow(ax, (x+.03, 6.10), (x2-.05, 6.10))
    box(ax, .75, 2.15, 6.45, 1.70,
        'Khi train: ảnh gốc + motion blur tổng hợp\n(p = 0,5; nhiều góc và độ dài kernel)',
        ORANGE_LIGHT, size=17)
    box(ax, 8.10, 2.15, 6.45, 1.70,
        'CTC loss so với nhãn chữ thật\nCập nhật các khối màu xanh',
        TEAL_LIGHT, size=17)
    arrow(ax, (7.27, 3.0), (8.02, 3.0), color=ORANGE)
    ax.text(.75, 4.48, 'LÚC SUY LUẬN', fontsize=13, color=BLUE, fontweight='bold')
    ax.text(.75, 4.10, 'Chỉ đưa crop chữ vào S2_AUG; không cần ảnh rõ, nhãn thật hay teacher.',
            fontsize=15, color=INK)
    footer(ax, 'Nguồn: EXP-001 S2_AUG, repo SVTRv2 của nhóm. Ảnh chữ trong hình là minh họa tổng hợp, không phải ảnh test.')
    fig.savefig(OUT/'01_s2_architecture.png', dpi=160, bbox_inches='tight', pad_inches=.12)
    plt.close(fig)


def e2e_pipeline():
    fig, ax = canvas()
    heading(ax, 'E2E cuối: nhiều bộ đọc độc lập, chọn câu trả lời chung',
            'ULTIMATE / Global Spatial-first — trọng số các bộ đọc được giữ cố định khi suy luận')
    box(ax, .55, 4.80, 2.15, 1.30, 'Crop chữ\nRGB', BLUE_LIGHT, size=18)
    box(ax, 3.18, 4.80, 2.45, 1.30, 'SCOPE\nảnh đầy đủ\n+ crop chồng', BLUE_LIGHT, size=13.8)
    arrow(ax, (2.75,5.45),(3.13,5.45))
    # Independent recognizers, source S2 highlighted.
    ys=[6.10,4.83,3.56,2.29]
    labels=['B0\nSVTRv2 gốc','S2_AUG\nnhánh Danh','R3 + TTA\nnhánh artistic','WATERec-RS\nđầu AR riêng']
    fills=[GRAY,TEAL_LIGHT,GRAY,GRAY]
    for y,l,f in zip(ys,labels,fills):
        box(ax, 6.20, y, 2.25, 1.00, l, f, size=14.5)
        arrow(ax, (5.70,5.45), (6.13,y+.5), lw=1.5)
    ax.text(8.82, 2.77, 'R3 + WATERec\nsinh FUSE candidate', fontsize=11.5,
            color=MUTED, va='center')
    box(ax, 9.50, 4.90, 2.25, 1.25, 'Tạo các câu chữ\nứng viên', BLUE_LIGHT, size=16)
    for y in ys: arrow(ax,(8.53,y+.5),(9.45,5.52),lw=1.45)
    box(ax, 12.23, 4.90, 2.70, 1.25, 'Điểm CTC / AR\nảnh đầy đủ + từng crop', BLUE_LIGHT, size=15)
    arrow(ax,(11.82,5.52),(12.16,5.52))
    box(ax, 6.30, 1.03, 3.55, 1.00, 'Spatial-first: ưu tiên điểm crop\nkhi crop có bằng chứng', ORANGE_LIGHT, size=14)
    box(ax, 10.26, 1.03, 3.15, 1.00, 'Hiệu chỉnh điểm cố định\n+ chọn MAP', TEAL_LIGHT, size=14)
    box(ax, 13.83, 1.03, 1.55, 1.00, 'Chữ cuối', BLUE_LIGHT, size=16)
    arrow(ax,(13.55,4.80),(13.55,2.60));arrow(ax,(13.55,2.60),(8.07,2.10))
    arrow(ax,(9.92,1.53),(10.18,1.53));arrow(ax,(13.46,1.53),(13.77,1.53))
    ax.text(.63, 3.30, 'Không chọn nhánh theo nhãn test.\nKhông trộn tensor checkpoint.\nAdapter A1+A2+A3 chưa dùng ở E2E cuối.',
            fontsize=13, color=MUTED, linespacing=1.65)
    footer(ax, 'Nguồn: README và E2E_final/src/str_e2e/global_pipeline.py (main, 29/11/2026). E4-Batch tối ưu tốc độ, giữ kết quả.')
    fig.savefig(OUT/'02_e2e_ultimate_pipeline.png', dpi=160, bbox_inches='tight', pad_inches=.12)
    plt.close(fig)


def results():
    fig, axs = plt.subplots(1,2,figsize=(16,9),dpi=160)
    fig.patch.set_facecolor(BG)
    fig.suptitle('Kết quả đã đo: S2 riêng và pipeline E2E cuối', fontsize=25,
                 fontweight='bold', color=INK, x=.04, ha='left', y=.96)
    fig.text(.04,.90,'Hai phép đo dùng tập/protocol khác nhau; chỉ so B0 với phương pháp trong từng panel.',
             fontsize=13,color=MUTED)
    specs=[
      (axs[0], 'S2_AUG — motion blur IIIT5K',
       ['Ảnh gốc','Mờ nhẹ','Mờ vừa','Mờ nặng'],[98.60,98.03,94.30,80.23],
       [98.07,97.73,95.77,89.17],'S2_AUG',TEAL,'3.000 ảnh / mức; +8,93 điểm % ở blur nặng'),
      (axs[1], 'ULTIMATE / Spatial-first — full GPU',
       ['IIIT5K\nn=3.000','Blur f030\nn=200','Artistic\nn=898','Long text\nn=4.789'],
       [98.60,70.50,70.71,33.85],[99.33,84.00,83.41,62.12],
       'E2E cuối',BLUE,'Blur f030: +13,50 điểm %; E2E vẫn chậm hơn B0')]
    for ax,title,labels,base,method,name,color,note in specs:
        ax.set_facecolor(BG)
        x=np.arange(len(labels));w=.34
        ax.bar(x-w/2,base,w,label='B0 gốc',color='#aab8c9')
        ax.bar(x+w/2,method,w,label=name,color=color)
        for xi,a,b in zip(x,base,method):
            ax.text(xi-w/2,a+1.0,f'{a:.1f}',ha='center',va='bottom',fontsize=10.5,color=INK)
            ax.text(xi+w/2,b+1.0,f'{b:.1f}',ha='center',va='bottom',fontsize=10.5,color=INK)
        ax.set_xticks(x,labels,fontsize=11.5,color=INK)
        ax.set_ylim(0,110);ax.set_yticks([0,25,50,75,100]);ax.set_ylabel('Word accuracy (%)',color=MUTED)
        ax.grid(axis='y',color='#d9e1e9',lw=.8);ax.set_axisbelow(True)
        for spine in ax.spines.values():spine.set_visible(False)
        ax.set_title(title,color=INK,fontsize=17,fontweight='bold',pad=16)
        ax.legend(frameon=False,ncol=2,loc='upper left',fontsize=11.5)
        ax.text(.5,-.18,note,ha='center',va='top',transform=ax.transAxes,fontsize=11.5,color=MUTED)
    fig.text(.04,.045,'Nguồn: experiments/danh_motion_blur/evidence/final_accuracy_cer.csv và README full benchmark E2E (9.287 ca được chấm).',
             color=MUTED,fontsize=10)
    fig.tight_layout(rect=(.03,.10,.99,.87),w_pad=2.2)
    fig.savefig(OUT/'03_measured_results.png',dpi=160,bbox_inches='tight',pad_inches=.12)
    plt.close(fig)


def paired_changes():
    fig, ax = canvas()
    heading(ax, 'S2_AUG sửa được bao nhiêu ảnh mà B0 đọc sai?',
            'So từng ảnh IIIT5K với cùng nhãn thật; 3.000 ảnh ở mỗi mức blur')
    ax.text(.80, 6.92, 'BLUR NẶNG', fontsize=18, color=BLUE, fontweight='bold')
    box(ax, .85, 4.45, 6.70, 1.90,
        '299 ảnh: B0 sai, S2 đọc đúng', TEAL_LIGHT, size=23, color=TEAL)
    box(ax, 8.35, 4.45, 6.70, 1.90,
        '31 ảnh: B0 đúng, S2 đọc sai', ORANGE_LIGHT, size=23, color=ORANGE)
    ax.text(8.0, 3.94, 'Lợi ròng: 299 - 31 = 268 ảnh; +8,93 điểm % accuracy',
            ha='center', fontsize=18, color=INK, fontweight='bold')
    ax.plot([.85,15.05],[3.48,3.48],color=LINE,lw=1)
    ax.text(.80, 3.06, 'ẢNH GỐC', fontsize=18, color=BLUE, fontweight='bold')
    box(ax, .85, 1.45, 6.70, 1.25,
        '7 ảnh: B0 sai, S2 đọc đúng', TEAL_LIGHT, size=19, color=TEAL)
    box(ax, 8.35, 1.45, 6.70, 1.25,
        '23 ảnh: B0 đúng, S2 đọc sai', ORANGE_LIGHT, size=19, color=ORANGE)
    ax.text(8.0, .94, 'Ảnh gốc giảm 16/3.000 ảnh = -0,53 điểm %',
            ha='center', fontsize=15, color=MUTED)
    footer(ax, 'Nguồn: experiments/danh_motion_blur/evidence/final_paired_vs_B0.csv. Đây là số ca đo thật; repo không có crop test để vẽ ví dụ ảnh thật.')
    fig.savefig(OUT/'04_s2_paired_outcomes.png', dpi=160, bbox_inches='tight', pad_inches=.12)
    plt.close(fig)


def adapter_architecture():
    fig, ax = canvas()
    heading(ax, 'Danh: adapter A1+A2+A3 chỉnh feature ở ba Stage',
            'Thử nghiệm riêng của nhóm: khóa SVTRv2 gốc, chỉ train ba module adapter nhỏ')
    steps = [
        (.65,1.42,'Crop chữ',BLUE_LIGHT), (2.22,1.24,'Patch',GRAY),
        (3.60,1.24,'Stage 1',GRAY), (4.98,.80,'A1',ORANGE_LIGHT),
        (5.93,1.24,'Stage 2',GRAY), (7.31,.80,'A2',ORANGE_LIGHT),
        (8.26,1.24,'Stage 3',GRAY), (9.64,.80,'A3',ORANGE_LIGHT),
        (10.59,1.55,'FRM +\nRCTC',GRAY), (12.30,1.62,'Chữ\ndự đoán',BLUE_LIGHT)
    ]
    for x,w,label,fill in steps: box(ax,x,5.50,w,1.12,label,fill,size=14.5)
    for (x,w,_,_),(x2,_,_,_) in zip(steps,steps[1:]):
        arrow(ax,(x+w+.02,6.06),(x2-.05,6.06),lw=1.8)
    ax.text(8.0,4.96,'A1, A2, A3: học cách sửa đặc trưng sau mỗi Stage; các khối xám giữ nguyên.',
            ha='center',fontsize=15,color=INK)
    box(ax,1.03,2.90,6.35,1.32,
        'Chỉ 79.648 tham số adapter được train\nDữ liệu: Union14M + motion blur tổng hợp',
        ORANGE_LIGHT,size=17)
    box(ax,8.54,2.90,6.35,1.32,
        'Khi đọc ảnh: chỉ cần crop chữ\nKhông cần nhãn thật hay ảnh rõ',
        TEAL_LIGHT,size=17)
    ax.text(8.0,2.30,'Blur nặng: B0 80,23%  |  A1+A2+A3 84,20%  |  S2_AUG 89,17%',
            ha='center',fontsize=18,color=INK,fontweight='bold')
    ax.text(8.0,1.74,'Adapter có cải thiện, nhưng chưa được dùng trong pipeline E2E cuối của repo.',
            ha='center',fontsize=15,color=MUTED)
    footer(ax,'Nguồn: experiments/danh_motion_blur/EXP-006_stage-adapters/README.md. Adapter là thiết kế thử nghiệm của nhóm.')
    fig.savefig(OUT/'05_adapter_a123_architecture.png',dpi=160,bbox_inches='tight',pad_inches=.12)
    plt.close(fig)


if __name__=='__main__':
    s2_architecture();e2e_pipeline();results();paired_changes();adapter_architecture()
    for p in sorted(OUT.glob('*.png')):print(p,p.stat().st_size)
