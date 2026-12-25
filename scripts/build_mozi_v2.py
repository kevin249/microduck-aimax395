"""由原 MOZI 装配坐标生成 V2 轻量分体罩及训练用惯性参数。几何单位 mm。"""
from pathlib import Path
import hashlib
import json
import xml.etree.ElementTree as ET

import manifold3d as md
import numpy as np
from scipy.spatial.transform import Rotation
import trimesh as tm

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / ".upstream/mozi_rl/model"
OUT = ROOT / "tiny_sonic/assets/mozi_v2"
DENSITY = 1.24e-3  # 假定实心 PLA，g/mm³。未计胶层、涂层和导线。
M = md.Manifold


def block(center, size):
    return M.cube(size, center=True).translate(center)


def round_box(center, size, r):
    core = M.cube(np.array(size) - 2 * r, center=True)
    return core.minkowski_sum(M.sphere(r, 32)).translate(center)


def plate(center, width, height, depth, radius, axis):
    # 圆角端板，局部 Z 为厚度方向。
    core = md.CrossSection.square([width - 2 * radius, height - 2 * radius], center=True)
    part = core.offset(radius, quality=32).extrude(depth).translate([0, 0, -depth / 2])
    return part.rotate([(axis == 1) * 90, (axis == 0) * 90, 0]).translate(center)


def parts():
    # 头盔下端开口，沿 X 分前后两瓣，内壁与原头部之间留装配空间。
    shell = (round_box([7.5, 0, 25], [45, 41, 49], 6)
             - round_box([7.5, 0, 25], [43.4, 39.4, 47.4], 5.2))
    shell -= block([7.5, 0, -5], [60, 60, 22])
    yield "head", "helmet_front", shell ^ block([37.6, 0, 25], [60, 60, 60]), "orange"
    yield "head", "helmet_back", shell ^ block([-22.6, 0, 25], [60, 60, 60]), "orange"
    yield "head", "visor", plate([30.3, 0, 27], 29, 29, .6, 6, 0), "glass"
    # 中心通风镂空，原胸板保留。
    rim = plate([59.38, 0, 25.9], 36, 38, .8, 7, 0)
    yield "trunk", "chest", rim - plate([59.38, 0, 25.9], 28, 30, 2, 5, 0), "orange"
    for side, s in (("right", -1), ("left", 1)):
        hub = M.cylinder(1.6, 5.5, quality=36, center=True).rotate([90, 0, 0])
        yield "head", side + "_hub", hub.translate([1.6, 21.3*s, 28]), "black"
        ear = plate([-9, 23*s, 28], 28, 7, 1.8, 3.4, 1)
        yield "head", side + "_ear", ear, "orange"
        for joint, xyz, w, h, axis in (
            ("shoulder_roll", [-14.5, 13.25*s, -28.5], 20, 10, 1),
            ("hip_yaw", [27.7, 0, -31], 26, 21, 0),
            ("knee", [1, 4.2*s, -26], 18, 32, 1),
        ):
            body = side + "_" + joint
            yield body, body + "_panel", plate(xyz, w, h, .8, 4, axis), "orange"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fmt(v):
    return " ".join(format(x, ".13g") for x in v)


def balance(node, components):
    # 合并质心与完整惯性张量，原模型为主轴坐标，分件已在连杆坐标内。
    m0 = float(node.get("mass"))
    p0 = np.fromstring(node.get("pos"), sep=" ")
    R = Rotation.from_quat(np.roll(np.fromstring(node.get("quat"), sep=" "), -1)).as_matrix()
    I0 = R @ np.diag(np.fromstring(node.get("diaginertia"), sep=" ")) @ R.T
    entries = [(m0, p0, I0)] + [(c.volume * DENSITY * 1e-3, c.center_mass * .001,
                                c.moment_inertia * DENSITY * 1e-9) for c in components]
    mass = sum(m for m, _, _ in entries)
    pos = sum(m * p for m, p, _ in entries) / mass
    inertia = np.zeros((3, 3))
    for m, p, I in entries:
        d = p - pos
        inertia += I + m * (d @ d * np.eye(3) - np.outer(d, d))
    assert np.linalg.eigvalsh(inertia)[0] > 0
    return dict(mass=fmt([mass]), pos=fmt(pos), fullinertia=fmt(inertia[[0,1,2,0,0,1], [0,1,2,1,2,2]]))


def build():
    OUT.mkdir(exist_ok=True, parents=True)
    robot = MODEL / "mjcf/robot_moziv1.1.xml"
    xml = ET.parse(robot)
    result = dict(density_g_cm3=DENSITY * 1000, robot_sha256=hashlib.sha256(robot.read_text(encoding="utf8").encode()).hexdigest(), parts=[], inertia={}, stock={})
    groups = {}
    for body, name, solid, color in parts():
        assert solid.status() == md.Error.NoError
        mesh = solid.to_mesh()
        m = tm.Trimesh(mesh.vert_properties[:, :3], mesh.tri_verts)
        assert m.is_volume and m.body_count == 1, name
        f = OUT / (name + ".stl")
        m.export(f)
        m = tm.load_mesh(f)
        assert m.is_volume and m.body_count == 1, name
        groups.setdefault(body, []).append(m)
        result["parts"].append(dict(name=name, body=body, color=color, file=f.name, sha256=digest(f),
                                    mass_g=round(m.volume*DENSITY, 6), bounds_mm=m.bounds.round(4).tolist()))
    for body, meshes in groups.items():
        result["inertia"][body] = balance(xml.find(f".//body[@name='{body}']/inertial"), meshes)
    for asset in xml.findall("./asset/mesh"):
        src = MODEL / "meshes" / asset.get("file")
        result["stock"][src.name] = digest(src)
    # 将原脚的可视表面按三角面分色，不修改任一顶点、碰撞面、安装孔或质量。
    result["paint"] = []
    for side in ("right", "left"):
        src = MODEL / "meshes" / (side + "_ankle_roll.STL")
        m = tm.load_mesh(src, process=False)
        x, y, z = (m.triangles_center * 1000).T
        tip = (x > 39) & (z > -23.5)
        for color, select in (("orange", tip), ("black", ~tip)):
            f = OUT / f"{side}_foot_{color}.obj"
            sub = m.submesh([select], append=True, repair=False)
            sub.merge_vertices()
            f.write_text(tm.exchange.obj.export_obj(sub, include_normals=False, digits=10), encoding="utf-8")
            result["paint"].append(dict(name=f.stem, body="foot" if side=="right" else "foot_2",
                                        color=color, file=f.name, sha256=digest(f)))
    result["extra_g"] = round(sum(c["mass_g"] for c in result["parts"]), 5)
    print(result["extra_g"], "g", [(c["name"],round(c["mass_g"],2)) for c in result["parts"]])
    (OUT / "manifest.json").write_text(json.dumps(result, indent=2, sort_keys=True)+"\n", encoding="utf-8")


if __name__ == "__main__":
    build()
