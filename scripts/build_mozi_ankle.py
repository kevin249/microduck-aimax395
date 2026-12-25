"""V2 踝俯仰轴相对脚板后移。原脚板、侧摆电机、两端轴承和小腿电机均不缩放。"""
from pathlib import Path
import json
import xml.etree.ElementTree as ET
import numpy as np
import trimesh as tm
from build_mozi_v2 import OUT, MODEL, digest, balance


def modify(m, side, offset):
    # 原模型 X 朝前。两端座向前平移，靠俯仰舵机的贴合面留在原地。
    n = m.copy()
    x = m.vertices[:,0]
    weight = np.clip((side*x-10.) / (3.5 if side < 0 else 2.5),0.,1.)
    n.vertices[:,0] += offset * weight
    assert n.is_volume and (n.area_faces > 0).all()
    return n


def generate(offset):
    folder = OUT / f"r{offset}"
    folder.mkdir(exist_ok=True)
    robot = ET.parse(MODEL / "mjcf/robot_moziv1.1.xml")
    config = {"offset_mm":offset, "links":{}}
    for side, foot in (("right","foot"),("left","foot_2")):
        link = side+"_ankle_pitch"
        stock = tm.load_mesh(MODEL / "meshes" / (link + ".STL"))
        stock.apply_scale(1000)
        parts = sorted(stock.split(only_watertight=False,repair=False),key=lambda p:-abs(p.volume))
        assert len(parts)==20 and all(parts[i].is_volume for i in (0,1,3))
        assert np.allclose([parts[0].bounds[0,0],parts[1].bounds[1,0],parts[3].bounds[1,0]],[-18.5,13.5,20.])
        new = parts.copy()
        new[0],new[1] = modify(parts[0], -1, offset), modify(parts[1], 1, offset)
        new[3] = parts[3].copy().apply_translation([offset,0,0])
        for i,name in enumerate(("rear","front")):
            new[i].export(folder / f"{side}_{name}.stl")
        # 只对两支架及前转轴做新旧体积分差，不重复计入原模型质量。
        diff = []
        for i in (0,1,3):
            old = parts[i].copy()
            old.invert()
            diff.extend([old, new[i]])
        node = robot.find(f".//body[@name='{link}']")
        inertia = balance(node.find("inertial"),diff)
        pos = node.find(f"body[@name='{foot}']").get("pos").split()
        pos[0] = f"{(offset-18.5)*.001:.7f}"
        f = folder / (link+".stl")
        tm.util.concatenate(new).apply_scale(.001).export(f)
        config["links"][link] = dict(foot=foot, pos=" ".join(pos), inertia=inertia, file=f.name, sha256=digest(f))
        print(offset,side,inertia["mass"],len(stock.faces),sum(len(m.faces) for m in new))
    (folder / "mount.json").write_text(json.dumps(config,indent=2)+"\n",encoding="utf8",newline="\n")


if __name__ == "__main__":
    for d in (1,2):
        generate(d)
