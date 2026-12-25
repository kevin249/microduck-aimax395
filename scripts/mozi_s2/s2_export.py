"""导出 S2 机械方案：STL、BOM、装配矩阵、GLB。零件本地坐标毫米，装配 GLB 以米为单位。"""
import sys
from pathlib import Path
V3DIR = Path(__file__).resolve().parents[1] / 'mozi_v3'
if str(V3DIR) not in sys.path:
    sys.path.insert(0, str(V3DIR))
import csv, json
from dataclasses import asdict
import numpy as np
import trimesh as tm
from states import V2, rotate
from design import tf
import s2_design as D
from s2_design import pieces, assembly, pose, K, OUT


def cad(scene, filename):
    clone = scene.copy()
    clone.apply_transform(tf(rotate('x', -np.pi / 2)))
    clone = clone.scaled(.001)
    clone.export(OUT / filename)
    assert np.allclose(tm.load_scene(OUT / filename).bounds, clone.bounds, atol=1.e-6)


def original():
    src = tm.load_scene(V2 / 'MOZI-V2/MOZI-V2.glb')
    for name in src.graph.nodes_geometry:
        mat, key = src.graph[name]
        g = src.geometry[key].copy().apply_transform(mat)
        g.apply_transform(tf(rotate('x', np.pi / 2))).apply_scale(1000)
        yield name, g


def views():
    dz = D.SHANK - 60.0
    full = tm.Scene()
    for name, m in original():
        if not any(x in name for x in ('knee', 'ankle', 'foot')):
            full.add_geometry(m, node_name=name, geom_name=name, transform=tf(t=[0, 0, dz]))
    scene = None
    parts = None
    for side, sign in [('left', 1), ('right', -1)]:
        parts = pieces(side)
        scene = assembly(parts)
        for name, solid in scene.geometry.items():
            mat = scene.graph[name][0]
            full.add_geometry(solid.copy(), node_name=side + '_' + name, geom_name=side + '_' + name,
                              transform=tf(t=[23.68, sign * 48.5, 27.5]) @ mat)
    return full, scene, parts


PURCHASED = [
    ('舵机', '原 V2 踝俯仰舵机（29.4×20×34）', 2, 21.0, '沿用 V3，每踝 2 台'),
    ('十字轴', '45# 钢，芯块 8×8×8，4×轴颈 Ø3.0', 1, 5.0, '轴颈端面 X ±8.5 / Y ±8.7'),
    ('轴承碗', '法兰铜套 Ø5.0×Ø3.05×3.0（法兰 Ø6.4×0.7）', 4, 0.50, '2 只压入脚板叉耳，2 只压入小腿叉耳'),
    ('护罩螺钉', 'M2×6 自攻', 2, 0.15, 'V3 原护罩安装孔 x=14, z=18/42'),
    ('推杆球头端', 'Ø5.3 球头（占位）', 4, 0.225, 'V3 原推杆两端'),
    ('推杆销', 'Ø2 销 ×2/腿', 2, 0.23, 'V3 原摇臂销与脚板销'),
]


def bom(parts):
    rows = []
    idx = 1
    seen = {}
    order = []
    for i in parts:
        key = i.name.replace('_plus', '').replace('_minus', '')
        if key not in order:
            order.append(key)
        if key not in seen:
            g = i.solid
            kind = '3D打印件' if i.make else '机加/采购件(占位)'
            spec = 'PLA 1.24 g/cm³' if i.make else ('钢 7.8' if key == 'cross' else '铜 8.5' if key.startswith('cup') else '按件')
            seen[key] = dict(no=idx, name=key, group=i.group, kind=kind, spec=spec, qty=0,
                             extents=[round(float(x), 3) for x in g.extents],
                             density=i.density or '按件',
                             mass=round(float(g.volume * i.density / 1000), 3) if i.density else None,
                             note='')
            idx += 1
        seen[key]['qty'] += 1
    for key in order:
        rows.append(seen[key])
    for n, spec, q, g, note in PURCHASED:
        rows.append(dict(no=idx, name=n, group='—', kind='标准件', spec=spec, qty=q,
                         extents=[None, None, None], density='—', mass=round(g * q, 3), note=note))
        idx += 1
    return rows


def main():
    path = OUT / 'STL-mm'
    path.mkdir(parents=True, exist_ok=True)
    full, scene, parts = views()
    cad(full, 'MOZI-S2.glb')
    cad(scene, 'S2-ankle.glb')
    cad(assembly(parts, hide=['cowl']), 'S2-open.glb')
    cad(assembly(parts, np.radians(-20), np.radians(12)), 'S2-pitch-20-roll12.glb')

    rows = bom(parts)
    with (OUT / 'BOM.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['序号', '零件名', '运动组', '类别', '材料/规格', '单腿数量', '整机数量',
                    '长X_mm', '宽Y_mm', '高Z_mm', '密度_g_cm3', '单腿小计_g', '备注'])
        for r in rows:
            ext = r['extents']
            w.writerow([r['no'], r['name'], r['group'], r['kind'], r['spec'], r['qty'], r['qty'] * 2,
                        *(ext if ext[0] is not None else ['', '', '']),
                        r['density'], r['mass'], r['note']])
    for i in parts:
        if i.make and i.name != 'arm_minus':
            name = {'carrier': 'carrier_right', 'arm_plus': 'arm'}.get(i.name, i.name)
            i.solid.export(path / (name + '.stl'))
    pieces('left')[0].solid.export(path / 'carrier_left.stl')
    # 参考 STL：十字轴与轴承碗（机加/采购件）
    byname = {p.name: p for p in parts}
    byname['cross'].solid.export(path / 'cross_ref.stl')
    byname['cup_y_plus'].solid.export(path / 'cup_ref.stl')
    for file in path.glob('*.stl'):
        m = tm.load_mesh(file)
        assert m.is_volume and m.body_count == 1, file.name

    foot_mass = sum(i.solid.volume * i.density / 1000 for i in parts if i.group == 'foot' and i.density)
    unit_mass = sum((i.solid.volume * i.density / 1000) if i.density else 21.0 for i in parts)
    print('mass foot', round(foot_mass, 3))
    print('mass unit (with 2 servos@21g)', round(unit_mass, 3))
    print('new bounds', scene.bounds.round(2).tolist())
    print('full bounds', full.bounds.round(2).tolist())
    params = dict(link=asdict(K), length=K.length, shank=D.SHANK,
                  cross=dict(core=D.CORE, pin_d=D.PIN_D, pin_x_end=D.PIN_X_END, pin_y_end=D.PIN_Y_END,
                             post_x=D.POST_X, post_t=D.POST_T, lug_y=D.LUG_Y, lug_t=D.LUG_T,
                             bore_d=D.BORE_D, cup_od=D.CUP_OD, cup_id=D.CUP_ID,
                             cup_flange_od=D.CUP_FLANGE_OD, cup_flange_t=D.CUP_FLANGE_T),
                  zero={k: m.tolist() for k, m in pose().items()})
    (OUT / 'assembly-mm.json').write_text(json.dumps(params, indent=2), encoding='utf-8')


if __name__ == '__main__':
    main()
