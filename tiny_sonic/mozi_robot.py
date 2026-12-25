"""选择 MOZI 实体版本。只读取固定上游资源，在进程私有目录组合 MJCF。"""
from functools import lru_cache
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import xml.etree.ElementTree as ET

VARIANT = os.environ.get("MOZI_ROBOT", "v2")
MODEL_ID = {"v1": "moziv1.1-1128", "v2-visual": "mozi-v2-visual", "v2": "mozi-v2",
            "v2-r1": "mozi-v2-r1", "v2-r2": "mozi-v2-r2"}.get(VARIANT)
if MODEL_ID is None:
    raise ValueError("MOZI_ROBOT 只支持 v1、v2-visual、v2、v2-r1 或 v2-r2")
ASSETS = Path(__file__).resolve().parent / "assets/mozi_v2"
MOUNT = ASSETS / VARIANT[-2:] if VARIANT.startswith("v2-r") else None
SCENE = "model/mjcf/scene_moziv1.1.xml"
ROBOT = "model/mjcf/robot_moziv1.1.xml"
COLORS = {"orange": ".98 .355 .085 1", "black": ".105 .124 .149 1", "glass": ".024 .046 .068 1"}


def metadata():
    result = {"robot_id": MODEL_ID}
    if VARIANT != "v1":
        h = sha256((ASSETS / "manifest.json").read_bytes())
        if MOUNT:
            h.update((MOUNT / "mount.json").read_bytes())
        result["robot_assets_sha256"] = h.hexdigest()
    return result


def check_resume(checkpoint):
    saved = checkpoint.get("training_actuator", {})
    if saved.get("robot_id", "moziv1.1-1128") != MODEL_ID or (
            VARIANT != "v1" and saved.get("robot_assets_sha256") != metadata()["robot_assets_sha256"]):
        raise ValueError("机器人版本或分件已变化。跨版迁移请用 --init 和新的输出路径，禁止直接 --resume")


def verify(path, expected):
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"MOZI 资产校验不一致 {path}")
    return str(path)


def assemble(upstream, folder):
    """生成独立的训练机器人和位置控制场景，网格使用绝对路径。"""
    upstream = Path(upstream).resolve()
    cfg = json.loads((ASSETS / "manifest.json").read_text(encoding="utf-8"))
    source = (upstream / ROBOT).read_text(encoding="utf-8")
    if sha256(source.encode()).hexdigest() != cfg["robot_sha256"]:
        raise ValueError("V2 需要与装配基准一致的原版机器人 XML")
    robot = ET.fromstring(source)
    robot.set("model", MODEL_ID)
    # 历史导航场景会重定位 meshdir。保留该属性，资产本身使用绝对路径。
    robot.find("compiler").set("meshdir", str(upstream / "model/meshes") + "/")
    assets = robot.find("asset")
    for mesh in assets.findall("mesh"):
        filename = mesh.get("file")
        mesh.set("file", verify(upstream / "model/meshes" / filename, cfg["stock"][filename]))
    bodies = {b.get("name"): b for b in robot.iter("body")}
    if MOUNT:
        mount = json.loads((MOUNT / "mount.json").read_text(encoding="utf-8"))
        for name, cfg_link in mount["links"].items():
            path = verify(MOUNT / cfg_link["file"], cfg_link["sha256"])
            assets.find(f"mesh[@name='{name}']").set("file", path)
            bodies[name].find("inertial").attrib = cfg_link["inertia"]
            bodies[cfg_link["foot"]].set("pos", cfg_link["pos"])
    for name, body in bodies.items():
        visual = body.find("geom[@group='2']")
        if name in ("foot", "foot_2"):
            body.remove(visual)
        else:
            warm = name == "trunk" or name.endswith(("elbow", "shoulder_pitch", "knee", "hip_yaw"))
            visual.set("rgba", COLORS["orange" if warm else "black"])
        if VARIANT != "v2-visual" and name in cfg["inertia"]:
            body.find("inertial").attrib = cfg["inertia"][name]
    for piece in cfg["parts"] + cfg["paint"]:
        body = bodies[piece["body"]]
        key = "v2_" + piece["name"]
        solid = "mass_g" in piece
        mesh = ET.SubElement(assets, "mesh", name=key, file=verify(ASSETS / piece["file"], piece["sha256"]))
        if solid:
            mesh.set("scale", ".001 .001 .001")
        else:
            mesh.set("inertia", "shell")
        ET.SubElement(body, "geom", name=key, mesh=key, type="mesh", rgba=COLORS[piece["color"]],
                      group="2", contype="0", conaffinity="0", mass="0")
        if solid and VARIANT != "v2-visual":
            ET.SubElement(body, "geom", name=piece["body"]+"_"+key+"_collision", mesh=key,
                          type="mesh", group="3", mass="0", rgba="0 0 0 0")
    # 面板印刷的弧形眼睛只参与显示。
    ET.SubElement(assets, "material", name="v2_led", rgba=".2 .91 1 1", emission=".65")
    for sign in (-1, 1):
        arc = [(0.03063, .0068 * sign + .0032 * math.cos(j * math.pi / 8),
                .025 + .004 * math.sin(j * math.pi / 8)) for j in range(9)]
        for start, stop in zip(arc, arc[1:]):
            ET.SubElement(bodies["head"], "geom", type="capsule", size=".00073", material="v2_led",
                          fromto=" ".join(map(str, start + stop)), group="2", contype="0", conaffinity="0", mass="0")
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    scene = ET.parse(upstream / SCENE)
    scene.getroot().set("model", MODEL_ID + "_scene")
    scene.find("include").set("file", "robot.xml")
    for name, tree in [("robot", ET.ElementTree(robot)), ("scene", scene)]:
        ET.indent(tree)
        tree.write(folder / (name + ".xml"), encoding="utf-8")


@lru_cache(maxsize=None)
def _workspace(upstream, pid):
    folder = TemporaryDirectory(prefix="mozi-v2-")
    assemble(upstream, folder.name)
    return folder


def xml_path(upstream, *, scene=False):
    if VARIANT == "v1":
        return Path(upstream) / (SCENE if scene else ROBOT)
    folder = _workspace(Path(upstream).resolve(), os.getpid())
    return Path(folder.name) / ("scene.xml" if scene else "robot.xml")
