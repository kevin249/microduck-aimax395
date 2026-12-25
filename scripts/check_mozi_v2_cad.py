"""静态装配审查。用独立三角网格检测分件和原装配件的干涉，不调用物理引擎。"""
import csv
import json
from pathlib import Path
import xml.etree.ElementTree as ET
import itertools

import fcl
import numpy as np
from scipy.spatial.transform import Rotation
import trimesh as tm

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / ".upstream/mozi_rl/model"
ASSETS = ROOT / "tiny_sonic/assets/mozi_v2"
REPORT = ROOT / "runs/mozi-shell-concept/V2"


def vec(node, attr):
    return np.fromstring(node.get(attr, "0 0 0"), sep=" ")


def bvh(m):
    b = fcl.BVHModel()
    b.beginModel(len(m.vertices), len(m.faces))
    b.addSubModel(np.asarray(m.vertices), np.asarray(m.faces, dtype=np.int32))
    b.endModel()
    return fcl.CollisionObject(b)


def check():
    REPORT.mkdir(exist_ok=True, parents=True)
    source = ET.parse(MODEL / "mjcf/robot_moziv1.1.xml")
    parts = json.loads((ASSETS / "manifest.json").read_text(encoding="utf-8"))["parts"]
    nodes, parents, meshes, axes = {}, {}, {}, {}
    owners, objs, bounds = {}, {}, {}
    for b in source.iter("body"):
        name = b.get("name")
        nodes[name] = vec(b, "pos") * 1000
        for child in b.findall("body"):
            parents[child.get("name")] = name
        j = b.find("joint")
        if j.get("type") != "free":
            assert np.all(vec(j, "pos") == 0)
            axes[name] = (vec(j, "axis"), vec(j, "range"))
        g = b.find("geom")
        meshes[name] = tm.load_mesh(MODEL / "meshes" / (g.get("mesh") + ".STL"))
        meshes[name].apply_scale(1000).apply_translation(vec(g,"pos") * 1000)
        owners[name] = name
    for p in parts:
        owners[p["name"]] = p["body"]
        meshes[p["name"]] = tm.load_mesh(ASSETS / p["file"])
    for n, m in meshes.items():
        objs[n] = bvh(m)
        bounds[n] = m.bounding_box.vertices
    pieces = [p["name"] for p in parts]
    pairs = [(a,b) for a in pieces for b in nodes] + list(itertools.combinations(pieces, 2))
    # 非运动配合面需单独报告。只检新增件，保留原模型的原有排除对。
    moving = {}
    for n in nodes:
        chain = []
        while n in parents:
            chain.append(n)
            n = parents[n]
        for k in chain:
            moving.setdefault(k, set()).add(chain[0])
    rows, fits, example = [], [], {}
    req = fcl.CollisionRequest(num_max_contacts=1)
    dr = fcl.DistanceRequest()
    def sample(group, angles):
        transforms, limits = {}, {}
        for n, t in nodes.items():
            R, pos = transforms.get(parents.get(n), (np.eye(3), np.zeros(3)))
            if n in angles:
                transforms[n] = (R @ Rotation.from_rotvec(axes[n][0] * angles[n]).as_matrix(), pos + R @ t)
            else:
                transforms[n] = (R, pos + R @ t)
        for n, obj in objs.items():
            R, pos = transforms[owners[n]]
            obj.setTransform(fcl.Transform(R,pos))
            v = bounds[n] @ R.T + pos
            limits[n] = (v.min(0),v.max(0))
        hits = []
        for a,b in pairs:
            if angles and not any((owners[a] in moving[k]) != (owners[b] in moving[k]) for k in angles):
                continue
            alo,ahi = limits[a]
            blo,bhi = limits[b]
            gap = max(np.max(alo-bhi),np.max(blo-ahi))
            mount = owners[a] == owners[b]
            if mount:
                d = fcl.distance(objs[a],objs[b],dr,fcl.DistanceResult())
                if b == owners[a] or d < .05:
                    fits.append((a,b,round(max(0.,d),5)))
                if d > .00001 or b in pieces:
                    continue
            if gap > 0:
                continue
            if fcl.collide(objs[a],objs[b],req,fcl.CollisionResult()):
                hits.append(a+"/"+b)
                example.setdefault(a+"/"+b, str(angles))
        rows.append([group, json.dumps(angles),len(hits),";".join(hits)])
    sample("home",{})
    for n,(_,limits) in axes.items():
        for angle in np.linspace(*limits, 33):
            sample(n,{n:float(angle)})
    for side,foot in (("right","foot"),("left","foot_2")):
        pitch = side+"_ankle_pitch"
        for p,r in itertools.product(np.linspace(*axes[pitch][1],21),np.linspace(*axes[foot][1],13)):
            sample(side+"_ankle", {pitch:float(p),foot:float(r)})
    for name, headers, data in [
        ("sweep",["分组","弧度","干涉数","干涉对"],rows),
        ("fit",["分件","配合件","最小表面距离_mm"],fits)]:
        with (REPORT / (name+".csv")).open("w",encoding="utf-8-sig",newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(headers)
            writer.writerows(data)
    print(len(rows),sum(bool(r[2]) for r in rows),example)
    print(fits)
    if example:
        raise SystemExit(1)


if __name__ == "__main__":
    check()
