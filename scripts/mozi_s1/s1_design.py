"""MOZI V3-S1：球窝踝 + 防转杆 + V3 并联推杆（两舵机）。单位 mm，X 前 Y 左 Z 上。"""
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

OUT = V2.parent / 'S1'

# ---- S1 踝部球窝 + 防转杆参数（mm）----
BALL_R = 4.0          # 脚板球头半径（Ø8 钢球）
SOCK_R = 4.05         # 小腿球窝内半径（径向间隙 0.05）
BOSS_R = 6.5          # 小腿球窝座外半径
RING_RO = 6.3         # 压环外半径
RING_Z0 = -1.0        # 压环下沿 z（球心为 0）
RING_SCREW_Y = 5.15   # 压环 2×M2 螺钉孔 y 坐标
PED_R = 3.0           # 脚板球头立柱半径
PED_TOP = -8.0        # 立柱顶面 z（接球头杆）
STUD_NECK_R = 1.0     # 球头杆颈半径
ANTI_A = 9.0          # 防转杆脚板锚点 (a,0,0)
ANTI_B = 22.0         # 防转杆小腿锚点 (0,b,0)
ANTI_L = float(np.hypot(ANTI_A, ANTI_B))
ANTI_BALL_R = 1.8
ANTI_ROD_R = 1.0
ANTI_PIN_R = 0.9


def frame(side):
    m = tm.load_mesh(SRC / (side + '_knee.STL'))
    m.apply_scale(1000).apply_translation([0, 14.5 if side == 'left' else -14.5, 60])
    part = M(md.Mesh(m.vertices.astype('f'), m.faces.astype('uint32'))).trim_by_plane([0, 0, 1], 50.2)
    for s in (-1, 1):
        part += box([3, 19.45 * s, 49.1], [15, 7.1, 6.4])
        part += box([6, 22.1 * s, 29.6], [22, 1.8, 39.2]) - box([6, s * 22.1, 30], [14, 6, 25])
        part += box([8, 19.4 * s, 46.65], [15, 6, 1.7])
        part += box([-6.1, 22.1 * s, 33.4], [3.2, 1.8, 22])
        part += box([-7.1, 21.15 * s, 33.4], [1.5, 3.4, 22])
    base = roundplate([7.8, 0, 10.15], [15.4, 46, 1.6], 3)
    base += box([0, 0, 10.45], [8, 18.4, 1.0])
    for s in (-1, 1):
        base -= box([7, s * 15, 11], [8, 8, 6])
    part += base
    # S1 球窝座：下段 r6.5 z0..3（压环螺钉），中段 r5.2 z3..4.5，上颈 r3 z4.5..9.6
    part += cylinder([0, 0, 1.5], BOSS_R, 3.0)
    part += cylinder([0, 0, 3.75], 5.2, 1.5)
    part += cylinder([0, 0, 7.05], 3.0, 5.1)
    part -= M.sphere(SOCK_R, 48)
    for s in (-1, 1):
        part -= cylinder([0, s * RING_SCREW_Y, 1.5], 1.0, 3.0)
    # S1 防转杆上锚点臂：z 5..7.5，球头孔 @ (0,ANTI_B)
    part += box([0, (2.5 + ANTI_B - 2.0) / 2, 6.25], [5, ANTI_B - 4.5, 2.5])
    part += cylinder([0, ANTI_B, 6.25], 2.5, 2.5)
    part -= cylinder([0, ANTI_B, 3.9], ANTI_PIN_R, 4.2)
    # 中央隔板 + 侧梁底边 + 护罩螺孔（同 V3）
    part += box([7, 0, 27.5], [9, .9, 34.8])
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
    # S1 球头座立柱（z -22.5..-8）
    deck += cylinder([0, 0, -15.25], PED_R, 14.5)
    # S1 防转杆下锚点立柱（x=9, z -22.5..-2.5）
    deck += cylinder([ANTI_A, 0, -12.5], 1.5, 20.0)
    # 鞋头与后跟体量（z -22.5..-18.5）
    deck += roundplate([30, 0, -20.5], [36, 38, 4], 12)
    deck += roundplate([-30, 0, -20.5], [24, 38, 4], 10)
    return deck


def ring():
    band = cylinder([0, 0, RING_Z0 / 2], RING_RO, -RING_Z0)
    band -= M.sphere(SOCK_R, 48)
    band -= box([-6.3, 0, RING_Z0 / 2], [2.0, 3.0, 2.0])
    for s in (-1, 1):
        band -= cylinder([0, s * RING_SCREW_Y, RING_Z0 / 2], 1.0, 2.0)
    return band


def ball_stud():
    s = M.sphere(BALL_R, 48)
    s += cylinder([0, 0, -6.0], STUD_NECK_R, 5.0)
    return s


def anti_pin_calf():
    s = M.sphere(ANTI_BALL_R, 24).translate([0, ANTI_B, 0])
    s += cylinder([0, ANTI_B, 3.0], ANTI_PIN_R, 4.0)
    return s


def anti_pin_foot():
    s = M.sphere(ANTI_BALL_R, 24).translate([ANTI_A, 0, 0])
    s += cylinder([ANTI_A, 0, -2.0], ANTI_PIN_R, 2.0)
    return s


def anti_rod():
    return cylinder([0, 0, ANTI_L / 2], ANTI_ROD_R, ANTI_L - 3.6)


def pieces(side='right'):
    items = []

    def add(n, s, c, g='calf', density=1.24, make=True):
        m = s if isinstance(s, tm.Trimesh) else mesh(s)
        if make:
            assert m.body_count == 1, (n, m.body_count)
        items.append(Part(n, m, c, g, density, make))

    add('carrier', frame(side), 'graphite')
    add('cowl', guard(), 'orange')
    add('ring', ring(), 'aqua')
    add('deck', shoe(), 'orange', 'foot')
    add('tread', roundplate([4.175, 0, -26.5], [95.35, 44, 2], 10), 'rubber', 'foot', 1.2)
    add('ball_stud', ball_stud(), 'metal', 'foot', 7.8, False)
    add('anti_pin_foot', anti_pin_foot(), 'brass', 'foot', 7.8, False)
    add('anti_pin_calf', anti_pin_calf(), 'brass', 'calf', 7.8, False)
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
    add('anti_rod', anti_rod(), 'metal', 'anti', 2.7, False)
    add('anti_end0', M.sphere(ANTI_BALL_R, 24), 'brass', 'anti', 3.0, False)
    add('anti_end1', M.sphere(ANTI_BALL_R, 24).translate([0, 0, ANTI_L]), 'brass', 'anti', 3.0, False)
    return items


def pose(p=0., r=0.):
    Rp = rotate('y', p)
    result = dict(calf=np.eye(4), foot=tf(Rp @ rotate('x', r)))
    for s, key in [(1, 'plus'), (-1, 'minus')]:
        a = K.solve(p, r, s)
        top = K.upper(a, s)
        lower = K.lower(p, r, s)
        rot = rotate('x', a if s == 1 else np.pi - a)
        result['arm_' + key] = tf(rot, [-12, s * K.y, K.z])
        result['rod_' + key] = tm.geometry.align_vectors([0, 0, 1], top - lower)
        result['rod_' + key][:3, 3] = lower
    A = (Rp @ rotate('x', r)) @ np.array([ANTI_A, 0, 0])
    C = np.array([0, ANTI_B, 0])
    result['anti'] = tm.geometry.align_vectors([0, 0, 1], C - A)
    result['anti'][:3, 3] = A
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
    print('anti_L', ANTI_L)
    for i in pieces():
        print(i.name, i.group, i.solid.bounds.round(2).tolist(), round(i.solid.volume * i.density / 1000, 3))
