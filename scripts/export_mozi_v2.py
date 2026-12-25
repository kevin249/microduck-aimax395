"""导出可搬移的 V2 MJCF、全机静态装配 GLB 与分件表。无需启动仿真。"""
import csv
import json
from pathlib import Path
import shutil
import sys
import xml.etree.ElementTree as ET

import numpy as np
import trimesh as tm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tiny_sonic.mozi_robot import ASSETS, MOUNT, VARIANT, assemble

UPSTREAM = ROOT / ".upstream/mozi_rl"
OUTPUT = ROOT / "runs/mozi-shell-concept/V2"
EXPORT = OUTPUT / ("MOZI-" + VARIANT.upper())


def main():
    if VARIANT != "v2" and not MOUNT:
        raise ValueError("导出整机需使用物理版 v2")
    assemble(UPSTREAM, EXPORT)
    tree = ET.parse(EXPORT / "robot.xml")
    tree.find("compiler").set("meshdir", "meshes/")
    files = {}
    for mesh in tree.findall("./asset/mesh"):
        src = Path(mesh.get("file"))
        key = "v2" if src.parent == ASSETS else "stock"
        if MOUNT and src.parent == MOUNT:
            key = MOUNT.name
        dest = EXPORT / "meshes" / key / src.name
        dest.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(src, dest)
        mesh.set("file", key + "/" + src.name)
        files[mesh.get("name")] = (dest, float(mesh.get("scale","1").split()[0]))
    tree.write(EXPORT / "robot.xml", encoding="utf-8")
    shutil.copyfile(UPSTREAM / "LICENSE", EXPORT / "LICENSE")
    shutil.copyfile(ASSETS / "manifest.json", EXPORT / "manifest.json")
    shutil.copyfile(ROOT / "docs/mozi-v2.md", EXPORT / "README.md")
    if MOUNT:
        for f in list(MOUNT.glob("*_front.stl"))+list(MOUNT.glob("*_rear.stl"))+[MOUNT/"mount.json"]:
            shutil.copyfile(f,EXPORT / "meshes" / MOUNT.name / f.name)
        for name in ("check_mozi_ankle.py","build_mozi_ankle.py"):
            shutil.copyfile(ROOT / "scripts" / name, EXPORT / name)
        shutil.copyfile(OUTPUT / "ankle-sweep.csv", EXPORT / "ankle-sweep.csv")
    cfg = json.loads((ASSETS / "manifest.json").read_text(encoding="utf-8"))
    with (EXPORT / "parts.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["分件","随动连杆","安装坐标系","X尺寸_mm","Y尺寸_mm","Z尺寸_mm","估计质量_g","配色"])
        for p in cfg["parts"]:
            size = np.diff(p["bounds_mm"], axis=0)[0].round(3)
            writer.writerow([p["file"],p["body"],"原连杆局部坐标",*size,p["mass_g"],p["color"]])
    # 输出静态装配，GLB 使用米和 Y 向上。原模型所有关节均取零位。
    scene = tm.Scene()
    def visit(body, prev):
        pos = prev + np.fromstring(body.get("pos","0 0 0"), sep=" ")
        for i, g in enumerate(body.findall("geom[@group='2']")):
            if "mesh" in g.attrib:
                path, scale = files[g.get("mesh")]
                m = tm.load_mesh(path).apply_scale(scale)
                m.apply_translation(np.fromstring(g.get("pos", "0 0 0"), sep=" "))
                color = np.fromstring(g.get("rgba"), sep=" ")
            else:
                segment = np.fromstring(g.get("fromto"), sep=" ").reshape(2, 3)
                m = tm.creation.cylinder(radius=float(g.get("size")), segment=segment)
                color = np.array([.2, .91, 1., 1.])
            m.apply_translation(pos)
            m.visual.face_colors = np.rint(color * 255).astype(np.uint8)
            key = g.get("name") or body.get("name") + "_" + str(i)
            scene.add_geometry(m, geom_name=key, node_name=key)
        for child in body.findall("body"):
            visit(child,pos)
    visit(tree.find("./worldbody/body"),np.zeros(3))
    scene.apply_transform(tm.transformations.rotation_matrix(-np.pi/2, [1,0,0]))
    scene.apply_translation([0, -scene.bounds[0,1], 0])
    scene.export(EXPORT / (EXPORT.name + ".glb"))
    print("GLB mm",scene.extents * 1000)
    for name in ("fit.csv","sweep.csv"):
        shutil.copyfile(OUTPUT / name, EXPORT / name)
    for name in ("build_mozi_v2.py", "check_mozi_v2_cad.py", "export_mozi_v2.py"):
        shutil.copyfile(ROOT / "scripts" / name, EXPORT / name)
    shutil.copyfile(ROOT / "tiny_sonic/mozi_robot.py", EXPORT / "mozi_robot.py")


if __name__ == "__main__":
    main()
