"""S1 详细加工图：每件三视图 + 总尺寸标注 + 特征尺寸表 + 技术要求 + 标题栏；输出 PNG 与合并 PDF。"""
import sys
from pathlib import Path
V3DIR = Path(__file__).resolve().parents[1] / 'mozi_v3'
if str(V3DIR) not in sys.path:
    sys.path.insert(0, str(V3DIR))
import numpy as np
import trimesh as tm
from PIL import Image, ImageDraw, ImageFont
import s1_design as D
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


def merged_mesh(parts, mats=None):
    out = []
    for i in parts:
        m = i.solid.copy()
        if mats is not None:
            m.apply_transform(mats[i.group])
        out.append(m)
    return tm.util.concatenate(out)


def proj(mesh, az, el, target, scale, w, h):
    b = basis(az, el)
    pts = (mesh.vertices - target) @ b.T
    x = pts[:, 0] * scale + w / 2
    y = -pts[:, 1] * scale + h / 2
    return x.min(), y.min(), x.max(), y.max()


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
               views, features, notes, fig=None):
    img = Image.new('RGB', (W, H), 'white')
    d = ImageDraw.Draw(img)
    d.rectangle([24, 24, W - 24, H - 24], outline=(40, 60, 75), width=2)
    d.text((48, 34), title, font=font(30, True), fill='#162b3b')
    d.text((48, 74), subtitle, font=font(16), fill='#506473')
    d.text((W - 48, 40), 'MOZI V3-S1 · 加工图', font=font(16), fill='#586b78', anchor='ra')
    d.text((W - 48, 62), '单位 mm · 未注公差 ±0.10 · 未注圆角 R0.5', font=font(14), fill='#586b78', anchor='ra')

    # 三视图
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

    # 特征尺寸表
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

    # 技术要求
    nx = 980
    d.text((nx, ty), '技术要求', font=f_h, fill='#162b3b')
    d.line([(nx, ty + 28), (W - 48, ty + 28)], fill=(40, 60, 75), width=2)
    yy = ty + 38
    for line in notes:
        d.text((nx + 4, yy), '· ' + line, font=f_t, fill='#33475a')
        yy += 26

    # 标题栏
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
    if fig is not None:
        fig.save(path)
    else:
        img.save(path)
    return img


def main():
    DRAW.mkdir(parents=True, exist_ok=True)
    parts = D.pieces('right')
    byname = {p.name: p for p in parts}
    sheets = []

    # 00 总装图
    asm = D.assembly(parts)
    asm_open = D.assembly(parts, hide=['cowl'])
    v = [('侧视 XZ（右腿）', asm, 90, 0), ('正视 YZ', asm, 0, 0), ('俯视 XY', asm, -90, 90)]
    feats = [
        ('膝轴–踝球心距', '60.0'),
        ('踝球心–地面', '27.5'),
        ('脚板包络（X×Y）', '95.35 × 44.0（后缘 −43.5，前缘 +51.85）'),
        ('踝球头 / 球窝', 'Ø8.0 钢球 / R4.05 球窝（间隙 0.05）'),
        ('压环', 'z −1.0..0，内球面 R4.05，下口 Ø7.84，2×M2'),
        ('摇臂轴', '(−12, ±10.8, 35.85)，半径 20，零位 −6°'),
        ('推杆', '上球心 x=−21；下球心 (−16, ±15, −8)；中心距 44.889'),
        ('防转杆', 'A=(9,0,0)，C=(0,22,0)，杆长 23.77（对俯仰/侧倾严格不变）'),
        ('工作范围', '俯仰 ±50°、侧倾 ±30°（存档 −47.6..+45.8 / −24.6..+24.4）'),
        ('最大踝倾角', '56.17°（球窝+压环已扫掠校核）'),
        ('执行器', '2× 原 V2 舵机 / 踝（沿用），全机 19 执行器不变'),
        ('单腿质量', '101.0 g（含 2×舵机 42 g）'),
    ]
    notes = [
        '静态 CAD 干涉扫描：网格 1581 姿态 + 存档 13,055 帧，双腿内/跨腿/大腿均 0 干涉。',
        '球头、销轴为占位件，需按实物球窝、螺母、轴肩、锁紧件替换并复测。',
        'STL 仅用于外形评审，承力件建议 CNC 或加厚壁厚后打样。',
        '装配顺序：球头螺栓拧入脚板立柱 → 压环卡入球头后 M2 固定 → 套入小腿球窝 → 装推杆/摇臂。',
        '防转杆两端球头螺栓分别装于脚板立柱 (9,0,0) 与小腿垫块 (0,22,0)。',
    ]
    sheets.append(make_sheet(DRAW / '00_总装图.png', 'S1 总装图 · 球窝踝 + 防转杆 + 并联推杆',
                             '右腿，零位；俯仰 p 正=压脚尖，侧倾 r 正=抬左缘', 'S1-00',
                             '右小腿总成（左腿镜像）', 'PLA / 钢 / 采购件', '1 套/腿', '101.0 g',
                             v, feats, notes))

    # 01 踝部详图（放大 + 引出标注）
    def detail():
        img = Image.new('RGB', (W, H), 'white')
        d = ImageDraw.Draw(img)
        d.rectangle([24, 24, W - 24, H - 24], outline=(40, 60, 75), width=2)
        d.text((48, 34), 'S1 踝部球窝详图', font=font(30, True), fill='#162b3b')
        d.text((48, 74), '球窝 + 压环 + 防转杆锚点（右腿，零位；尺寸单位 mm）', font=font(16), fill='#506473')
        vw, vh = 760, 700
        az, el, target, sc = 90, 0, np.array([2., 0., 6.]), 8.0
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
            ((0, 0, 0), '球头 Ø8.0（球心 0,0,0）'),
            ((0, 0, -0.5), '压环 Ø12.6×1.0，内球面 R4.05，下口 Ø7.84'),
            ((0, 0, 3.0), '球窝座阶梯：Ø13.0 z0–3 / Ø10.4 z3–4.5 / Ø6.0 z4.5–9.6'),
            ((0, 0, 8.0), '球窝座颈部 Ø6.0（接小腿底板 z=9.35）'),
            ((9, 0, 0), '防转杆脚板锚点 A(9,0,0)，立柱 Ø3.0'),
            ((0, 22, 0), '防转杆小腿锚点 C(0,22,0)，杆长 23.77'),
            ((0, 0, -8), '球头立柱 Ø6.0，顶面 z=−8.0（M3 螺孔）'),
        ]
        for i, (wp, txt) in enumerate(pts):
            callout(d, to_px(wp), (860, oy + 50 + i * 92), txt, f, anchor='lm')
        # 特征表 + 说明
        feats = [
            ('球头 / 球窝', 'Ø8.0 钢球 / R4.05，径向间隙 0.05'),
            ('最大倾角', '56.17°（俯仰 ±50°、侧倾 ±30° 组合）'),
            ('压环锁止', '内球面 R4.05，z −1..0，下口 Ø7.84，开口 2.3，2×M2×5'),
            ('球窝座', 'Ø13.0 z0–3.0 / Ø10.4 z3.0–4.5 / Ø6.0 z4.5–9.6'),
            ('压环螺孔', '2×M2 @ (0, ±5.15)，深 3.0'),
            ('防转锚点', 'A(9,0,0) 脚板 / C(0,22,0) 小腿，L=23.77'),
            ('防转杆间隙', '与球窝座最小径向间隙 0.27（扫掠 0 干涉）'),
        ]
        ty = 850
        d.text((48, ty - 30), '特征尺寸', font=font(17, True), fill='#162b3b')
        for i, (k, val) in enumerate(feats):
            d.text((48, ty + i * 23), k, font=font(14), fill='#33475a')
            d.text((250, ty + i * 23), val, font=font(14), fill='#162b3b')
        d.rectangle([24, 1024, W - 24, H - 24], outline=(40, 60, 75), width=2)
        d.text((40, 1038), '图号 S1-01', font=font(15, True), fill='#162b3b')
        d.text((220, 1038), '零件名称：踝部球窝总成', font=font(15, True), fill='#162b3b')
        d.text((700, 1038), '材料：PLA + 钢球', font=font(15, True), fill='#162b3b')
        d.text((1100, 1038), '比例 8.5:1', font=font(15, True), fill='#162b3b')
        img.save(DRAW / '01_踝部球窝详图.png')
        return img

    sheets.append(detail())

    # 02/03 carrier right/left
    for side, no in (('right', '02'), ('left', '03')):
        m = byname['carrier'].solid if side == 'right' else D.mesh(D.frame('left'))
        sm = single_scene(m)
        v = [('侧视 XZ', sm, 90, 0), ('正视 YZ', sm, 0, 0), ('俯视 XY', sm, -90, 90)]
        feats = [
            ('外形（X×Y×Z）', '27.0 × 47.5 × 69.0'),
            ('球窝内球面', 'R4.05（Ø8.1），球心 (0,0,0)'),
            ('球窝座阶梯', 'Ø13.0 z0–3.0 / Ø10.4 z3.0–4.5 / Ø6.0 z4.5–9.6'),
            ('压环螺孔', '2×M2 @ (0, ±5.15)，深 3.0'),
            ('防转臂', 'z 5.0–7.5，宽 5.0，y 2.5–20.0'),
            ('防转垫块', 'Ø5.0 @ (0,22,6.25)，球头孔 Ø1.8'),
            ('护罩螺孔', '2×Ø2.1 通孔 @ x=14，z=18 / 42'),
            ('上端接口', '沿用原膝安装面（原 STL 截断 z=50.2）'),
            ('质量 / 材料', '10.26 g / PLA（1.24 g/cm³）'),
        ]
        notes = [
            '球窝腔 R4.05 需保证内表面光洁，建议 0.12 层高、100% 局部填充或 PETG。',
            '压环螺孔 M2 攻丝深 3.0，可用自攻螺钉替代（预留 0.05 间隙）。',
            '防转垫块球头孔 Ø1.8 与 M2 球头螺栓过盈配合。',
            '打印方向：膝安装面朝上，球窝开口朝下，需支撑。',
            '左右件仅膝安装耳镜像，其余特征相同。' if side == 'left' else '左右件仅膝安装耳镜像（左件见 S1-03）。',
        ]
        sheets.append(make_sheet(DRAW / f'{no}_carrier_{side}.png', f'S1 小腿支架（carrier_{side}）',
                                 '球窝座 + 防转臂 + 舵机/摇臂安装架', f'S1-{no}',
                                 f'carrier_{side}', 'PLA', '1', '10.26 g', v, feats, notes))

    # 04 cowl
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
    sheets.append(make_sheet(DRAW / '04_cowl.png', 'S1 前护罩（cowl）', '沿用 V3 圆润 U 形护面',
                             'S1-04', 'cowl', 'PLA', '1', '3.77 g', v, feats, notes))

    # 05 deck
    m = byname['deck'].solid
    sm = single_scene(m)
    v = [('侧视 XZ', sm, 90, 0), ('正视 YZ', sm, 0, 0), ('俯视 XY', sm, -90, 90)]
    feats = [
        ('外形（X×Y×Z）', '95.35 × 44.08 × 23.0'),
        ('底板', '厚 3.0（z −25.5..−22.5），轮廓圆角 R14'),
        ('鞋头体量', '36 × 38 × 4 @ (30, 0, −20.5)'),
        ('后跟体量', '24 × 38 × 4 @ (−30, 0, −20.5)'),
        ('球头立柱', 'Ø6.0 @ (0,0)，顶面 z=−8.0，M3 螺孔深 6'),
        ('防转立柱', 'Ø3.0 @ (9,0)，顶面 z=−2.5'),
        ('下球头座', '2× 球心 (−16, ±15, −8)；销孔 Ø2.3，轴线 (0, ±cos20.5°, −sin20.5°)'),
        ('质量 / 材料', '26.87 g / PLA（1.24 g/cm³）'),
    ]
    notes = [
        '球头立柱顶面攻 M3 深 6，用于固定踝球头螺栓。',
        '下球头销孔 Ø2.3 配 Ø2 销，配合间隙 0.15。',
        '鞋体量较 V3 增加约 13 g；如需减重可将鞋头/后跟改为 1.5 壁中空。',
        '打印方向：鞋底朝下，球头立柱朝上，需支撑下球座悬伸。',
    ]
    sheets.append(make_sheet(DRAW / '05_deck.png', 'S1 鞋形脚板（deck）',
                             '去掉减重孔平板，改鞋头/后跟体量 + 球头/防转立柱', 'S1-05',
                             'deck', 'PLA', '1', '26.87 g', v, feats, notes))

    # 06 tread
    m = byname['tread'].solid
    sm = single_scene(m)
    v = [('侧视 XZ', sm, 90, 0), ('正视 YZ', sm, 0, 0), ('俯视 XY', sm, -90, 90)]
    feats = [
        ('外形（X×Y×Z）', '95.35 × 44.0 × 2.0'),
        ('轮廓圆角', 'R10'),
        ('质量 / 材料', '9.86 g / TPU 或橡胶（1.20 g/cm³）'),
    ]
    notes = ['与 deck 底面贴合，可点胶或双面胶固定。', '可裁切分段以增加弯折柔性。']
    sheets.append(make_sheet(DRAW / '06_tread.png', 'S1 鞋底（tread）', '沿用 V3 鞋底轮廓',
                             'S1-06', 'tread', 'TPU / 橡胶', '1', '9.86 g', v, feats, notes))

    # 07 ring
    m = byname['ring'].solid
    sm = single_scene(m)
    v = [('侧视 XZ', sm, 90, 0), ('正视 YZ', sm, 0, 0), ('俯视 XY', sm, -90, 90)]
    feats = [
        ('外形（X×Y×Z）', '12.6 × 12.6 × 1.0（Ø12.6 × 1.0）'),
        ('内球面', 'R4.05，z −1.0..0'),
        ('下口直径', 'Ø7.84（z=−1.0）'),
        ('开口', '2.3 mm（弹性卡入球头）'),
        ('螺孔', '2×Ø2.0 通孔 @ (0, ±5.15)'),
        ('质量 / 材料', '0.08 g / PLA 或 PETG'),
    ]
    notes = [
        '开口 2.3 需弹性张开卡入 Ø8 球头，建议 PETG 或尼龙打印。',
        '装配后用 2×M2×5 螺钉锁到球窝座。',
        '打印方向：平放，层高 0.12。',
    ]
    sheets.append(make_sheet(DRAW / '07_ring.png', 'S1 压环（ring）', '球窝压环 · 锁住球头赤道下方',
                             'S1-07', 'ring', 'PETG', '1', '0.08 g', v, feats, notes))

    # 08 arm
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
    sheets.append(make_sheet(DRAW / '08_arm.png', 'S1 摇臂（arm）', '沿用 V3 摇臂',
                             'S1-08', 'arm', 'PLA', '2', '1.03 g', v, feats, notes))

    # 合并 PDF 由 s1_pdf.py（Python314 + reportlab）完成
    print('sheets', len(sheets))


if __name__ == '__main__':
    main()
