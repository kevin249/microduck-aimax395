"""S2 详细加工图：总装 + 十字轴详图 + 每件三视图/尺寸/技术要求/标题栏；输出 PNG，PDF 由 s2_pdf.py 合并。"""
import sys
from pathlib import Path
V3DIR = Path(__file__).resolve().parents[1] / 'mozi_v3'
if str(V3DIR) not in sys.path:
    sys.path.insert(0, str(V3DIR))
import numpy as np
import trimesh as tm
from PIL import Image, ImageDraw, ImageFont
import s2_design as D
from render import viewport

OUT = D.OUT
DRAW = OUT / '图纸'
W, H = 1754, 1240


def font(size, bold=False):
    return ImageFont.truetype('C:/Windows/Fonts/msyh' + ('bd' if bold else '') + '.ttc', size)


def basis(az, el):
    a, e = np.radians([az, el])
    return np.array([[-np.sin(a), np.cos(a), 0],
                     [-np.cos(a) * np.sin(e), -np.sin(a) * np.sin(e), np.cos(e)],
                     [np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)]])


def single_scene(mesh, color='#aeb9c2'):
    s = tm.Scene()
    m = mesh.copy()
    m.visual.face_colors = tm.visual.color.hex_to_rgba(color)
    s.add_geometry(m, geom_name='part', node_name='part')
    return s


def arrow(d, tip, direction, size=9, color=(25, 45, 60)):
    dx, dy = direction
    n = np.hypot(dx, dy)
    dx, dy = dx / n, dy / n
    px, py = -dy, dx
    a = (tip[0], tip[1])
    b = (tip[0] - dx * size + px * size * 0.35, tip[1] - dy * size + py * size * 0.35)
    c = (tip[0] - dx * size - px * size * 0.35, tip[1] - dy * size - py * size * 0.35)
    d.polygon([a, b, c], fill=color)


def dim_h(d, x0, x1, y, text, f, color=(25, 45, 60), ext=None):
    d.line([(x0, y), (x1, y)], fill=color, width=2)
    arrow(d, (x0, y), (-1, 0), color=color)
    arrow(d, (x1, y), (1, 0), color=color)
    if ext:
        for x in (x0, x1):
            d.line([(x, ext[0]), (x, ext[1])], fill=(150, 160, 168), width=1)
    d.text(((x0 + x1) / 2, y - 6), text, font=f, fill=color, anchor='mb')


def dim_v(d, y0, y1, x, text, f, color=(25, 45, 60), ext=None):
    d.line([(x, y0), (x, y1)], fill=color, width=2)
    arrow(d, (x, y0), (0, -1), color=color)
    arrow(d, (x, y1), (0, 1), color=color)
    if ext:
        for y in (y0, y1):
            d.line([(ext[0], y), (ext[1], y)], fill=(150, 160, 168), width=1)
    d.text((x - 8, (y0 + y1) / 2), text, font=f, fill=color, anchor='rm')


def callout(d, pt, text_pos, text, f, color=(190, 70, 25), anchor='lm'):
    end = (text_pos[0] - 14, text_pos[1]) if anchor == 'lm' else text_pos
    d.line([pt, end], fill=color, width=2)
    d.ellipse([pt[0] - 3, pt[1] - 3, pt[0] + 3, pt[1] + 3], fill=color)
    d.text(text_pos, text, font=f, fill=color, anchor=anchor)


def make_sheet(path, title, subtitle, drawing_no, part_name, material, qty, mass,
               views, features, notes):
    img = Image.new('RGB', (W, H), 'white')
    d = ImageDraw.Draw(img)
    d.rectangle([24, 24, W - 24, H - 24], outline=(40, 60, 75), width=2)
    d.text((48, 34), title, font=font(30, True), fill='#162b3b')
    d.text((48, 74), subtitle, font=font(16), fill='#506473')
    d.text((W - 48, 40), 'MOZI V3-S2 · 加工图', font=font(16), fill='#586b78', anchor='ra')
    d.text((W - 48, 62), '单位 mm · 未注公差 ±0.10 · 未注圆角 R0.5', font=font(14), fill='#586b78', anchor='ra')

    vx = [48, 620, 1192]
    vy, vw, vh = 104, 540, 470
    f_dim = font(17, True)
    f_lbl = font(17, True)
    for k, (label, scene, az, el) in enumerate(views):
        x0 = vx[k]
        vv = []
        for node in scene.graph.nodes_geometry:
            mat, key = scene.graph[node]
            vv.append(tm.transform_points(scene.geometry[key].vertices, mat))
        vv = np.vstack(vv)
        b = basis(az, el)
        target = (vv.min(0) + vv.max(0)) / 2
        pts = (vv - target) @ b.T
        e1 = max(pts[:, 0].max() - pts[:, 0].min(), 1e-3)
        e2 = max(pts[:, 1].max() - pts[:, 1].min(), 1e-3)
        sc = min((vw - 130) / e1, (vh - 130) / e2)
        im = viewport(scene, vw * 2, vh * 2, az, el, sc * 2, target)
        im = im.resize((vw, vh), Image.Resampling.LANCZOS)
        img.paste(im, (x0, vy))
        d.rectangle([x0, vy, x0 + vw, vy + vh], outline=(190, 200, 206), width=1)
        d.text((x0 + 10, vy + 8), label, font=f_lbl, fill='#162b3b')
        xs = pts[:, 0] * sc + vw / 2
        ys = -pts[:, 1] * sc + vh / 2
        xmin, ymin, xmax, ymax = xs.min(), ys.min(), xs.max(), ys.max()
        gx, gy = x0, vy
        dim_h(d, gx + xmin, gx + xmax, gy + ymax + 24, f'{e1:.1f}', f_dim,
              ext=(gy + ymax + 2, gy + ymax + 30))
        dim_v(d, gy + ymin, gy + ymax, gx + xmin - 26, f'{e2:.1f}', f_dim,
              ext=(gx + xmin - 2, gx + xmin - 30))

    tx, ty = 48, 610
    tw = 900
    f_h = font(17, True)
    f_t = font(15)
    d.text((tx, ty), '特征尺寸与加工说明', font=f_h, fill='#162b3b')
    d.line([(tx, ty + 28), (tx + tw, ty + 28)], fill=(40, 60, 75), width=2)
    yy = ty + 38
    for label, val in features:
        d.text((tx + 6, yy), label, font=f_t, fill='#33475a')
        d.text((tx + 250, yy), val, font=f_t, fill='#162b3b')
        yy += 26
        if yy > 990:
            break

    nx = 980
    d.text((nx, ty), '技术要求', font=f_h, fill='#162b3b')
    d.line([(nx, ty + 28), (W - 48, ty + 28)], fill=(40, 60, 75), width=2)
    yy = ty + 38
    for line in notes:
        d.text((nx + 4, yy), '· ' + line, font=f_t, fill='#33475a')
        yy += 26

    tb_y = 1024
    d.rectangle([24, tb_y, W - 24, H - 24], outline=(40, 60, 75), width=2)
    cells = [('零件名称', part_name), ('图号', drawing_no), ('材料', material),
             ('单腿数量', qty), ('单件质量', mass), ('比例', '见图标注 / 1:1')]
    cw = (W - 48) / len(cells)
    for i, (k, v) in enumerate(cells):
        cx = 24 + i * cw
        d.line([(cx, tb_y), (cx, H - 24)], fill=(40, 60, 75), width=1)
        d.text((cx + 10, tb_y + 10), k, font=font(13), fill='#586b78')
        d.text((cx + 10, tb_y + 36), v, font=font(17, True), fill='#162b3b')
    img.save(path)
    return img


def main():
    DRAW.mkdir(parents=True, exist_ok=True)
    parts = D.pieces('right')
    byname = {p.name: p for p in parts}
    sheets = []

    asm = D.assembly(parts)
    v = [('侧视 XZ（右腿）', asm, 90, 0), ('正视 YZ', asm, 0, 0), ('俯视 XY', asm, -90, 90)]
    feats = [
        ('膝轴–踝中心距', '66.0（V3/S1 为 60，拉长 10%）'),
        ('踝中心–地面', '27.5'),
        ('脚板包络（X×Y）', '95.35 × 44.0（后缘 −43.5，前缘 +51.85）'),
        ('万向节', '十字轴式刚性万向节：芯 8×8×8，4×轴颈 Ø3.0'),
        ('脚板叉耳', 'x=±7.6，厚 2.6，宽 8.0，孔 Ø5.0（沿 X）'),
        ('小腿叉耳', 'y=±7.6，厚 3.0，宽 8.0，孔 Ø5.0（沿 Y）'),
        ('轴承碗', '4× 法兰铜套 Ø5.0×Ø3.05×3.0，法兰 Ø6.4×0.7'),
        ('摇臂轴', '(−12, ±10.8, 35.85)，半径 20，零位 −6°'),
        ('推杆', '上球心 x=−21；下球心 (−16, ±15, −8)；中心距 44.889'),
        ('工作范围', '俯仰 ±50°、侧倾 ±30°（存档 −47.6..+45.8 / −24.6..+24.4）'),
        ('执行器', '2× 原 V2 舵机 / 踝（沿用），全机 19 执行器不变'),
        ('单腿质量', '105.8 g（含 2×舵机 42 g）'),
    ]
    notes = [
        '十字轴式刚性万向节：结构简单、传动可靠、效率高；只允许俯仰+侧倾两转动自由度，无需防转杆。',
        '静态 CAD 干涉扫描：网格 1581 姿态 + 存档 13,055 帧，双腿内/跨腿/大腿均 0 干涉。',
        '轴承碗为占位件（法兰铜套），需按实物轴承碗、卡簧、锁紧件替换并复测。',
        '装配：十字轴四轴颈涂润滑脂 → 压入 4 只轴承碗（先脚板 2 只、后小腿 2 只）→ 法兰压配/点胶固定。',
        'STL 仅用于外形评审，承力件建议 CNC 或加厚壁厚后打样。',
    ]
    sheets.append(make_sheet(DRAW / '00_总装图.png', 'S2 总装图 · 十字轴式刚性万向节 + 小腿 66',
                             '右腿，零位；俯仰 p 正=压脚尖，侧倾 r 正=抬左缘', 'S2-00',
                             '右小腿总成（左腿镜像）', 'PLA / 钢 / 铜套', '1 套/腿', '105.8 g',
                             v, feats, notes))

    def detail():
        img = Image.new('RGB', (W, H), 'white')
        d = ImageDraw.Draw(img)
        d.rectangle([24, 24, W - 24, H - 24], outline=(40, 60, 75), width=2)
        d.text((48, 34), 'S2 踝部十字轴详图', font=font(30, True), fill='#162b3b')
        d.text((48, 74), '十字轴 + 叉耳 + 轴承碗（右腿，零位；尺寸单位 mm）', font=font(16), fill='#506473')
        vw, vh = 760, 700
        az, el, target, sc = 150, 18, np.array([1., 0., 2.]), 5.2
        im = viewport(asm, vw * 2, vh * 2, az, el, sc * 2, target)
        im = im.resize((vw, vh), Image.Resampling.LANCZOS)
        ox, oy = 48, 116
        img.paste(im, (ox, oy))
        d.rectangle([ox, oy, ox + vw, oy + vh], outline=(190, 200, 206), width=1)
        b = basis(az, el)

        def to_px(p):
            rel = np.asarray(p, float) - target
            return ox + rel @ b[0] * sc + vw / 2, oy - rel @ b[1] * sc + vh / 2

        f = font(15, True)
        pts = [
            ((0, 0, 0), '十字轴芯块 8×8×8'),
            ((8.5, 0, 0), 'X 轴颈 Ø3.0，端面 ±8.5（长 4.5）'),
            ((0, 8.7, 0), 'Y 轴颈 Ø3.0，端面 ±8.7（长 4.7）'),
            ((7.6, 0, -3), '脚板叉耳 x=±7.6，厚 2.6，宽 8.0，孔 Ø5.0'),
            ((0, 7.6, 3), '小腿叉耳 y=±7.6，厚 3.0，宽 8.0，孔 Ø5.0'),
            ((9.6, 0, 0), '轴承碗 Ø5.0×Ø3.05×3.0，法兰 Ø6.4×0.7'),
            ((0, 0, -8), '推杆下球心 (−16, ±15, −8)（脚板）'),
        ]
        for i, (wp, txt) in enumerate(pts):
            callout(d, to_px(wp), (860, oy + 50 + i * 92), txt, f, anchor='lm')
        feats = [
            ('万向节形式', '十字轴式刚性万向节（叉耳 + 十字轴 + 4×轴承碗）'),
            ('十字轴', '芯块 8×8×8；轴颈 Ø3.0，X 端 ±8.5 / Y 端 ±8.7'),
            ('叉耳孔', 'Ø5.0：脚板 x=±7.6（厚 2.6）；小腿 y=±7.6（厚 3.0）'),
            ('轴承碗', '体 Ø5.0×2.6(X)/3.0(Y)，内孔 Ø3.05，法兰 Ø6.4×0.7'),
            ('配合间隙', '轴颈-碗径向 0.025，端面 0.1；碗-孔压配 0.05'),
            ('摆角范围', '俯仰 ±50°、侧倾 ±30°（存档 −47.6/+45.8、−24.6/+24.4）'),
            ('自由度', '2（俯仰+侧倾），无偏航自由度 → 无需防转杆'),
        ]
        ty = 850
        d.text((48, ty - 30), '特征尺寸', font=font(17, True), fill='#162b3b')
        for i, (k, val) in enumerate(feats):
            d.text((48, ty + i * 23), k, font=font(14), fill='#33475a')
            d.text((250, ty + i * 23), val, font=font(14), fill='#162b3b')
        d.rectangle([24, 1024, W - 24, H - 24], outline=(40, 60, 75), width=2)
        d.text((40, 1038), '图号 S2-01', font=font(15, True), fill='#162b3b')
        d.text((220, 1038), '零件名称：踝部十字轴总成', font=font(15, True), fill='#162b3b')
        d.text((700, 1038), '材料：45# 钢 + 铜套', font=font(15, True), fill='#162b3b')
        d.text((1100, 1038), '比例 5.2:1', font=font(15, True), fill='#162b3b')
        img.save(DRAW / '01_踝部十字轴详图.png')
        return img

    sheets.append(detail())

    for side, no in (('right', '02'), ('left', '03')):
        m = byname['carrier'].solid if side == 'right' else D.mesh(D.frame('left'))
        sm = single_scene(m)
        v = [('侧视 XZ', sm, 90, 0), ('正视 YZ', sm, 0, 0), ('俯视 XY', sm, -90, 90)]
        feats = [
            ('外形（X×Y×Z）', '27.0 × 46.0 × 79.0'),
            ('小腿叉耳', 'y=±7.6，厚 3.0，宽 8.0（x ±4.0），z −4.0..10.9'),
            ('叉耳孔', 'Ø5.0 沿 Y（2×，压入轴承碗）'),
            ('膝安装面', '原膝 STL 截断 z=56.2；膝轴 z=66.0'),
            ('护罩螺孔', '2×Ø2.1 通孔 @ x=14，z=18 / 42'),
            ('侧梁/隔板', '拉长 6.0（侧梁 z 10..55.2，隔板 z 10.1..50.5）'),
            ('质量 / 材料', '10.61 g / PLA（1.24 g/cm³）'),
        ]
        notes = [
            '叉耳孔 Ø5.0 与轴承碗外径 Ø5.0 压配，建议先铰孔后压入。',
            '膝安装面沿用原膝 STL 截断 z=56.2（相对 V3 上移 6.0）。',
            '打印方向：膝安装面朝上，叉耳朝下，需支撑。',
            '左右件仅膝安装耳镜像，其余特征相同。' if side == 'left' else '左右件仅膝安装耳镜像（左件见 S2-03）。',
        ]
        sheets.append(make_sheet(DRAW / f'{no}_carrier_{side}.png', f'S2 小腿支架（carrier_{side}）',
                                 '十字轴小腿叉耳 + 舵机/摇臂安装架（小腿 66）', f'S2-{no}',
                                 f'carrier_{side}', 'PLA', '1', '10.61 g', v, feats, notes))

    m = byname['cowl'].solid
    sm = single_scene(m)
    v = [('侧视 XZ', sm, 90, 0), ('正视 YZ', sm, 0, 0), ('俯视 XY', sm, -90, 90)]
    feats = [
        ('外形（X×Y×Z）', '20.55 × 49.2 × 32.0'),
        ('壁厚', '1.6（外圆角 R5 / 内 R4）'),
        ('散热槽', '3× 23 × 2.4 @ z=24 / 30 / 36'),
        ('侧缺口', '2× 10 × 4 × 17 @ y=±24'),
        ('安装螺孔', '2×Ø2.1 @ x=14，z=18 / 42'),
        ('前盖压条', '1.6 × 3.4 × 10.5 @ x=20.7，y=±16.2，z=21.55'),
        ('质量 / 材料', '3.77 g / PLA（1.24 g/cm³）'),
    ]
    notes = [
        '沿用 V3 护罩造型，与 carrier 螺孔 x=14、z=18/42 对齐。',
        '前盖压条抵近舵机端盖外侧平面，预留 0.2 薄垫。',
        '打印方向：开口朝下，无需支撑或少量支撑。',
    ]
    sheets.append(make_sheet(DRAW / '04_cowl.png', 'S2 前护罩（cowl）', '沿用 V3 圆润 U 形护面',
                             'S2-04', 'cowl', 'PLA', '1', '3.77 g', v, feats, notes))

    m = byname['deck'].solid
    sm = single_scene(m)
    v = [('侧视 XZ', sm, 90, 0), ('正视 YZ', sm, 0, 0), ('俯视 XY', sm, -90, 90)]
    feats = [
        ('外形（X×Y×Z）', '95.35 × 44.08 × 29.5'),
        ('底板', '厚 3.0（z −25.5..−22.5），轮廓圆角 R14'),
        ('脚板叉耳', 'x=±7.6，厚 2.6，宽 8.0（y ±4.0），z −22.7..4.0'),
        ('叉耳孔', 'Ø5.0 沿 X（2×，压入轴承碗）'),
        ('下球头座', '2× 球心 (−16, ±15, −8)；销孔 Ø2.3，轴线 (0, ±cos20.5°, −sin20.5°)'),
        ('鞋头体量', '36 × 38 × 4 @ (30, 0, −20.5)'),
        ('后跟体量', '24 × 38 × 4 @ (−30, 0, −20.5)'),
        ('质量 / 材料', '27.36 g / PLA（1.24 g/cm³）'),
    ]
    notes = [
        '叉耳孔 Ø5.0 与轴承碗外径 Ø5.0 压配；两侧叉耳同轴度 ≤0.05。',
        '下球头销孔 Ø2.3 配 Ø2 销，配合间隙 0.15。',
        '打印方向：鞋底朝下，叉耳朝上，需支撑下球座悬伸。',
    ]
    sheets.append(make_sheet(DRAW / '05_deck.png', 'S2 鞋形脚板（deck）',
                             '十字轴脚板叉耳 + 鞋头/后跟体量', 'S2-05',
                             'deck', 'PLA', '1', '27.36 g', v, feats, notes))

    m = byname['tread'].solid
    sm = single_scene(m)
    v = [('侧视 XZ', sm, 90, 0), ('正视 YZ', sm, 0, 0), ('俯视 XY', sm, -90, 90)]
    feats = [
        ('外形（X×Y×Z）', '95.35 × 44.0 × 2.0'),
        ('轮廓圆角', 'R10'),
        ('质量 / 材料', '9.86 g / TPU 或橡胶（1.20 g/cm³）'),
    ]
    notes = ['与 deck 底面贴合，可点胶或双面胶固定。', '可裁切分段以增加弯折柔性。']
    sheets.append(make_sheet(DRAW / '06_tread.png', 'S2 鞋底（tread）', '沿用 V3 鞋底轮廓',
                             'S2-06', 'tread', 'TPU / 橡胶', '1', '9.86 g', v, feats, notes))

    m = byname['cross'].solid
    sm = single_scene(m, '#9fb0bd')
    v = [('侧视 XZ', sm, 90, 0), ('正视 YZ', sm, 0, 0), ('俯视 XY', sm, -90, 90)]
    feats = [
        ('外形（X×Y×Z）', '17.0 × 17.4 × 8.0'),
        ('芯块', '8.0 × 8.0 × 8.0'),
        ('X 轴颈', '2× Ø3.0，端面 ±8.5（长 4.5）'),
        ('Y 轴颈', '2× Ø3.0，端面 ±8.7（长 4.7）'),
        ('质量 / 材料', '5.00 g / 45# 钢（7.8 g/cm³）'),
    ]
    notes = [
        '四轴颈同轴度：X 两颈同轴 ≤0.02，Y 两颈同轴 ≤0.02，XY 垂直度 ≤0.03。',
        '轴颈表面 Ra1.6，与轴承碗内孔 Ø3.05 间隙 0.025。',
        '可由 Ø3 销轴 + 8³ 芯块焊接/一体车铣加工；3D 打印仅作样件。',
    ]
    sheets.append(make_sheet(DRAW / '07_cross.png', 'S2 十字轴（cross）',
                             '十字轴式刚性万向节十字轴 · 芯 8³ + 4×Ø3 轴颈', 'S2-07',
                             'cross', '45# 钢', '1', '5.00 g', v, feats, notes))

    m = byname['cup_y_plus'].solid
    sm = single_scene(m, '#c8a878')
    v = [('侧视 XZ', sm, 90, 0), ('正视 YZ', sm, 0, 0), ('俯视 XY', sm, -90, 90)]
    feats = [
        ('类型', '法兰盲孔轴承碗（铜套）'),
        ('外径 / 内孔', 'Ø5.0 / Ø3.05'),
        ('法兰', 'Ø6.4 × 0.7'),
        ('体长', 'Y 型（小腿）3.0；X 型（脚板）2.6'),
        ('内腔深', 'Y 2.8（6.0..8.8）；X 2.5（6.1..8.6）'),
        ('质量 / 材料', '0.52 g（Y）/ 0.48 g（X）/ 铜 8.5 g/cm³'),
    ]
    notes = [
        '每腿 4 只：2×X 型压入脚板叉耳，2×Y 型压入小腿叉耳。',
        '外径 Ø5.0 与叉耳孔 Ø5.0 压配（过盈 0.05 或胶粘）；法兰止挡于叉耳外侧。',
        '也可选用成品法兰含油轴承/铜套（内径 Ø3、外径 Ø5、法兰 Ø6.4）。',
    ]
    sheets.append(make_sheet(DRAW / '08_cup.png', 'S2 轴承碗（cup）',
                             '法兰盲孔铜套 · 4 只/腿', 'S2-08',
                             'cup（Y 型 / X 型）', '铜 / 含油轴承', '4', '0.50 g', v, feats, notes))

    m = byname['arm_plus'].solid
    sm = single_scene(m)
    v = [('侧视 XZ', sm, 90, 0), ('正视 YZ', sm, 0, 0), ('俯视 XY', sm, -90, 90)]
    feats = [
        ('外形（X×Y×Z）', '2.6 × 28.0 × 10.0'),
        ('摇臂半径', '20.0'),
        ('臂厚', '2.6'),
        ('轴心孔', 'Ø5.0'),
        ('端孔', 'Ø2.2'),
        ('质量 / 材料', '1.03 g / PLA 或铝（2.7）'),
    ]
    notes = ['沿用 V3 摇臂，与舵机输出盘连接。', '左右各 1 件（arm_plus / arm_minus 共用同一 STL）。']
    sheets.append(make_sheet(DRAW / '09_arm.png', 'S2 摇臂（arm）', '沿用 V3 摇臂',
                             'S2-09', 'arm', 'PLA', '2', '1.03 g', v, feats, notes))

    print('sheets', len(sheets))


if __name__ == '__main__':
    main()
