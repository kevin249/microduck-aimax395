"""V2 资产、版本隔离及物理接口回归。"""
import json
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from tiny_sonic import mozi_robot as robot
from tiny_sonic.upstream import ROOT


def test_checkpoint_identity():
    assert robot.VARIANT == os.getenv("MOZI_ROBOT", "v2")
    robot.check_resume({"training_actuator": robot.metadata()})
    if robot.VARIANT == "v1":
        robot.check_resume({})
    else:
        with pytest.raises(ValueError):
            robot.check_resume({})
        with pytest.raises(ValueError):
            robot.check_resume({"training_actuator": dict(robot.metadata(), robot_assets_sha256="stale")})


def test_fixed_motor_and_foot_interface(tmp_path):
    mj = pytest.importorskip("mujoco")
    upstream = Path(os.getenv("MOZI_UPSTREAM", ROOT / ".upstream/mozi_rl"))
    if not (upstream / robot.ROBOT).is_file() or robot.VARIANT == "v1":
        pytest.skip("需要原始模型与 V2 分件")
    robot.assemble(upstream, tmp_path)
    ref = ET.parse(upstream / robot.ROBOT)
    new = ET.parse(tmp_path / "robot.xml")
    for selector in (".//joint", ".//site", ".//actuator/general", ".//geom[@group='3']"):
        before = [n.attrib for n in ref.findall(selector)]
        after = [n.attrib for n in new.findall(selector) if "_v2_" not in n.get("name","")]
        assert before == after
    for body in ("foot", "foot_2"):
        key = f".//body[@name='{body}']/inertial"
        assert ref.find(key).attrib == new.find(key).attrib
    cfg = json.loads((robot.ASSETS / "manifest.json").read_text(encoding="utf-8"))
    a = mj.MjModel.from_xml_path(str(upstream / robot.ROBOT))
    b = mj.MjModel.from_xml_path(str(tmp_path / "robot.xml"))
    assert a.nu == b.nu == 19
    assert a.nq == b.nq == 26
    extra = cfg["extra_g"] / 1000 if robot.VARIANT != "v2-visual" else 0.
    expected = a.body_pos.copy()
    if robot.MOUNT:
        mount = json.loads((robot.MOUNT / "mount.json").read_text(encoding="utf-8"))
        for name, item in mount["links"].items():
            extra += float(item["inertia"]["mass"]) - a.body(name).mass.item()
            expected[a.body(item["foot"]).id,0] += mount["offset_mm"] * .001
    assert b.body_mass.sum() - a.body_mass.sum() == pytest.approx(extra, abs=1e-8)
    np.testing.assert_allclose(b.body_pos, expected, rtol=0, atol=1e-12)
    for field in ("jnt_axis", "jnt_range", "jnt_pos", "actuator_trnid", "site_pos"):
        np.testing.assert_array_equal(getattr(a, field), getattr(b, field))
    if robot.VARIANT == "v2-visual":
        np.testing.assert_array_equal(a.body_inertia, b.body_inertia)
        np.testing.assert_array_equal(a.body_ipos, b.body_ipos)
    assert len([g for g in new.findall(".//geom[@group='3']") if "_v2_" in g.get("name","")]) == (
        len(cfg["parts"]) if robot.VARIANT != "v2-visual" else 0)
