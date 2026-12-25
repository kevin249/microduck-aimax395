"""S1 渲染海报（正交 CAD 投影）。"""
import sys
from pathlib import Path
V3DIR = Path(__file__).resolve().parents[1] / 'mozi_v3'
if str(V3DIR) not in sys.path:
    sys.path.insert(0, str(V3DIR))
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import s1_design as D
from s1_export import views
from render import viewport

OUT = D.OUT


def poster():
    full, scene, items = views()
    opened = D.assembly(items, hide=['cowl'])

    def font(size, bold=False):
        return ImageFont.truetype('C:/Windows/Fonts/msyh' + ('bd' if bold else '') + '.ttc', size)

    board = Image.new('RGB', (1680, 1010), 'white')
    d = ImageDraw.Draw(board)

    def card(x, y, w, h, model, az, el, sc, ctr, title, subtitle):
        img = viewport(model, w * 2, (h - 90) * 2, az, el, sc * 2, ctr)
        board.paste(img.resize((w, h - 90), Image.Resampling.LANCZOS), (x, y))
        d.text((x + 8, y + h - 77), title, fill='#162b3b', font=font(24, True))
        d.text((x + 8, y + h - 39), subtitle, fill='#506473', font=font(18))

    d.text((44, 26), 'MOZI   /   V3-S1', font=font(38, True), fill='#d85a13')
    d.text((370, 26), '球窝踝 · 防转杆 · 并联推杆', font=font(36, True), fill='#152e40')
    d.text((1376, 43), '静态 CAD    /    结构样机', font=font(22), fill='#586b78')

    card(44, 116, 510, 862, full, 32, 9, 2.08, [24, 0, 163], '01   整机装配', '保留原膝轴与踝轴间距 60 mm')
    card(570, 116, 525, 424, scene, 90, 0, 3.0, [4, 0, 20], '02   S1 侧面  ·  同比例', '球窝踝 Ø8，后跟外廓 43.5 mm，鞋形脚板')
    card(1111, 116, 525, 424, opened, 34, 17, 2.55, [4, 0, 16], '03   拆下前护罩', '两台舵机竖置并排，输出轴朝后')
    card(570, 555, 525, 423, scene, 202, 14, 2.55, [4, 0, 18], '04   后侧传动', '青色摇臂推动两根银色连杆，金色为球头')
    card(1111, 555, 525, 423, scene, 150, 16, 4.2, [3, 0, 8], '05   踝部细节', '球窝+压环+防转杆（脚板锚 9，小腿锚 22）')
    board.save(OUT / 'S1.png')
    board.resize((1120, 673), Image.Resampling.LANCZOS).save(OUT / 'preview.png')


if __name__ == '__main__':
    poster()
