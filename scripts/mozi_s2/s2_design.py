"""MOZI V3-S2：小腿拉长 10%（膝踝 66）+ 十字轴式刚性万向节（V3 叉耳布局 + Ø5 轴承碗）+ 并联推杆。单位 mm。"""
import sys
from pathlib import Path
import numpy as np
import trimesh as tm
import manifold3d as md

V3DIR = Path(__file__).resolve().parents[1] / 'mozi_v3'
if str(V3DIR) not in sys.path:
    sys.path.insert(0, str(V3DIR))
from states import SRC, V2, rotate
from design import (M, K, PALETTE, Part, box, cylinder, roundplate, mesh,
                    guard, servo, arm, tf)

OUT = V2.parent / 'S2'

# ---- S2 参数（mm）----
SHANK = 66.0          # 膝-踝距（V3/S1 为 60，拉长 10%）
KNEE_TRIM = 56.2      # 原 50.2 + 6
# 十字轴式刚性万向节（沿用 V3 叉耳位置，加 Ø5 轴承碗）
CORE = 8.0            # 十字轴芯块边长（V3）
PIN_D = 3.0           # 轴颈直径（V3）
PIN_X_END = 8.5       # X 轴颈端面 |x|
PIN_Y_END = 8.7       # Y 轴颈端面 |y|
POST_X = 7.6          # 脚板叉耳中心 x=±7.6（V3）
POST_T = 2.6          # 脚板叉耳厚（X）
POST_W = 8.0          # 脚板叉耳宽（Y）
LUG_Y = 7.6           # 小腿叉耳中心 y=±7.6（V3）
LUG_T = 3.0           # 小腿叉耳厚（Y）
LUG_W = 8.0           # 小腿叉耳宽（X）
BORE_D = 5.0          # 叉耳孔 Ø5.0（压入轴承碗）
CUP_OD = 5.0
CUP_ID = 3.05
CUP_FLANGE_OD = 6.4
CUP_FLANGE_T = 0.7
# 轴承碗几何：脚板叉耳 x 6.3..8.9；小腿叉耳 y 6.1..9.1
CUP_X_BODY = (6.3, 8.9)
CUP_Y_BODY = (6.1, 9.1)
CUP_X_CAV = (6.1, 8.6)
CUP_Y_CAV = (6.0, 8.8)


def frame(side):
    m = tm.load_mesh(SRC / (side + '_knee.STL'))
    m.apply_scale(1000).apply_translation([0, 14.5 if side == 'left' else -14.5, SHANK])
    part = M(md.Mesh(m.vertices.astype('f'), m.faces.astype('uint32'))).trim_by_plane([0, 0, 1], KNEE_TRIM)
    dz = SHANK - 60.0
    for s in (-1, 1):
        part += box([3, 19.45 * s, 49.1 + dz], [15, 7.1, 6.4])
        part += box([6, 22.1 * s, 32.6], [22, 1.8, 45.2]) - box([6, s * 22.1, 30], [14, 6, 25])
        part += box([8, 19.4 * s, 46.65 + dz], [15, 6, 1.7])
        part += box([-6.1, 22.1 * s, 36.4], [3.2, 1.8, 28])
        part += box([-7.1, 21.15 * s, 36.4], [1.5, 3.4, 28])
    # V3 底板 + 小腿叉耳（y=±7.6）
    base = roundplate([7.8, 0, 10.15], [15.4, 46, 1.6], 3)
    base += box([0, 0, 10.45], [8, 18.4, 1.0])
    base -= box([0, 0, 8.85], [11, 12.2, 2.5])
    for s in (-1, 1):
        base -= box([7, s * 15, 11], [8, 8, 6])
        base += box([0, s * LUG_Y, 5.45], [LUG_W, LUG_T, 10.9]) + cylinder([0, s * LUG_Y, 0], 4, LUG_T, 1)
    part += base
    part -= cylinder([0, 0, 0], BORE_D / 2, 26, 1)       # Ø5 小腿叉耳孔（沿 Y）
    # 中央隔板 + 侧梁底边 + 护罩螺孔（护罩未改，z=18/42）
    part += box([7, 0, 30.3], [9, .9, 40.4])
    for s in (-1, 1):
        part += box([5, s * 22.05, 10.4], [16, 1.9, 1.8])
    for z in (18, 42):
        part -= cylinder([14, 0, z], 1.05, 55, 1) - box([14, 0, z], [4, 42, 4])
    return part


def shoe():
    deck = roundplate([4.175, 0, -24], [95.35, 44, 3], 14)
    for s in (-1, 1):
        center = K.lower(0., 0., s) + 5.15 * K.pin(s)
        head = cylinder([0, 0, 0], 2.85, 2.6, 1).rotate([-s * K.pin_deg, 0, 0]).translate(center)
        boss = (head + box([-K.rear, 19.3 * s, -22.45], [6, 3.8, .6])).hull()
        boss -= cylinder([0, 0, 0], 1.15, 10, 1).rotate([-s * K.pin_deg, 0, 0]).translate(center)
        deck += boss
        deck += box([0, s * 3.4, -21.6], [21, 2, 2.2])
    # V3 脚板叉耳（x=±7.6）
    for s in (-1, 1):
        deck += box([s * POST_X, 0, -11.3], [POST_T, POST_W, 22.8]) + cylinder([s * POST_X, 0, 0], 4, POST_T, 0)
    deck -= cylinder([0, 0, 0], BORE_D / 2, 26, 0)       # Ø5 脚板叉耳孔（沿 X）
    # 鞋头与后跟体量（z -22.5..-18.5）
    deck += roundplate([30, 0, -20.5], [36, 38, 4], 12)
    deck += roundplate([-30, 0, -20.5], [24, 38, 4], 10)
    return deck


def cross():
    c = box([0, 0, 0], [CORE, CORE, CORE])
    Lx = PIN_X_END - CORE / 2
    Ly = PIN_Y_END - CORE / 2
    for s in (-1, 1):
        c += cylinder([s * (CORE / 2 + Lx / 2), 0, 0], PIN_D / 2, Lx, 0)
        c += cylinder([0, s * (CORE / 2 + Ly / 2), 0], PIN_D / 2, Ly, 1)
    return c


def cup(axis, sign):
    """法兰盲孔轴承碗：压入叉耳孔，外法兰止挡；轴颈从内侧面插入。"""
    if axis == 0:
        b0, b1 = CUP_X_BODY
        c0, c1 = CUP_X_CAV
    else:
        b0, b1 = CUP_Y_BODY
        c0, c1 = CUP_Y_CAV
    body = cylinder([sign * (b0 + b1) / 2, 0, 0] if axis == 0 else [0, sign * (b0 + b1) / 2, 0],
                    CUP_OD / 2, b1 - b0, axis)
    fl = cylinder([sign * (b1 + CUP_FLANGE_T / 2), 0, 0] if axis == 0 else [0, sign * (b1 + CUP_FLANGE_T / 2), 0],
                  CUP_FLANGE_OD / 2, CUP_FLANGE_T, axis)
    cav = cylinder([sign * (c0 + c1) / 2, 0, 0] if axis == 0 else [0, sign * (c0 + c1) / 2, 0],
                   CUP_ID / 2, c1 - c0, axis)
    return body + fl - cav


def pieces(side='right'):
    items = []

    def add(n, s, c, g='calf', density=1.24, make=True):
        m = s if isinstance(s, tm.Trimesh) else mesh(s)
        if make:
            assert m.body_count == 1, (n, m.body_count)
        items.append(Part(n, m, c, g, density, make))

    add('carrier', frame(side), 'graphite')
    add('cowl', guard(), 'orange')
    add('deck', shoe(), 'orange', 'foot')
    add('tread', roundplate([4.175, 0, -26.5], [95.35, 44, 2], 10), 'rubber', 'foot', 1.2)
    add('cross', cross(), 'metal', 'cross', 7.8, False)
    add('cup_y_plus', cup(1, 1), 'brass', 'calf', 8.5, False)
    add('cup_y_minus', cup(1, -1), 'brass', 'calf', 8.5, False)
    add('cup_x_plus', cup(0, 1), 'brass', 'foot', 8.5, False)
    add('cup_x_minus', cup(0, -1), 'brass', 'foot', 8.5, False)
    for s, key in [(1, 'plus'), (-1, 'minus')]:
        add('servo_' + key, servo(s), 'dark', 'calf', 0, False)
        add('coupler_' + key, cylinder([-11.25, s * K.y, K.z], 2.46, 4.5, 0), 'brass', 'calf', 2.7, False)
        add('arm_' + key, arm(), 'aqua', 'arm_' + key, 2.7)
        add('top_pin_' + key, cylinder([(K.x + 12.) / 2, K.radius, 0], 1, -12 - K.x + 2, 0), 'metal', 'arm_' + key, 7.8, False)
        pin = cylinder([0, 0, 0], 1, 7.9, 1).rotate([-s * K.pin_deg, 0, 0])
        add('base_pin_' + key, pin.translate(K.lower(0., 0., s) + 2.95 * K.pin(s)), 'metal', 'foot', 7.8, False)
        L = K.length
        add('rod_' + key, cylinder([0, 0, L / 2], 1.15, L - 5.), 'metal', 'rod_' + key, 2.7, False)
        for j, z in enumerate((0, L)):
            add(f'end{j}_' + key, M.sphere(2.65, 24).translate([0, 0, z]), 'brass', 'rod_' + key, 3., False)
    return items


def pose(p=0., r=0.):
    Rp = rotate('y', p)
    result = dict(calf=np.eye(4), cross=tf(Rp), foot=tf(Rp @ rotate('x', r)))
    for s, key in [(1, 'plus'), (-1, 'minus')]:
        a = K.solve(p, r, s)
        top = K.upper(a, s)
        lower = K.lower(p, r, s)
        rot = rotate('x', a if s == 1 else np.pi - a)
        result['arm_' + key] = tf(rot, [-12, s * K.y, K.z])
        result['rod_' + key] = tm.geometry.align_vectors([0, 0, 1], top - lower)
        result['rod_' + key][:3, 3] = lower
    return result


def assembly(items, p=0., r=0., hide=()):
    scene = tm.Scene()
    mats = pose(p, r)
    for item in items:
        if item.name in hide:
            continue
        solid = item.solid.copy()
        solid.visual.face_colors = tm.visual.color.hex_to_rgba(PALETTE[item.color])
        scene.add_geometry(solid, geom_name=item.name, node_name=item.name, transform=mats[item.group])
    return scene


if __name__ == '__main__':
    print('shank', SHANK, 'rod', K.length)
    for i in pieces():
        print(i.name, i.group, i.solid.bounds.round(2).tolist(), round(i.solid.volume * i.density / 1000, 3))
