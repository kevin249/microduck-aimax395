"""Standalone MOZI MuJoCo preview and a bridge to the official policy replay."""
from contextlib import nullcontext
import math
import subprocess
import sys
import time

import mujoco as mj
import numpy as np


from .mozi_robot import MODEL_ID, SCENE, xml_path
JOINT_COUNT = 19


def position_scene(upstream, *, kp=32., torque_limit=2., support_platform=None, terrain_steps=()):
    spec = mj.MjSpec.from_file(str(xml_path(upstream, scene=True)))
    spec.option.integrator = mj.mjtIntegrator.mjINT_IMPLICITFAST
    if support_platform is not None and terrain_steps:
        raise ValueError("choose an isolated platform or ground-relative terrain steps")
    if support_platform is not None:
        # Keep the top as the controller's local ground plane and place the
        # surrounding floor below it at the inferred platform height.
        x, y = support_platform["center_xy_m"]
        width, depth = support_platform["half_size_xy_m"]
        height = support_platform["height_m"]
        if not np.isfinite([x, y, width, depth, height]).all() or min(width, depth, height) <= 0:
            raise ValueError("invalid finite support platform")
        floor = spec.geom("floor")
        floor.type = mj.mjtGeom.mjGEOM_BOX
        floor.pos[:] = [x, y, -.5 * height]
        floor.size[:] = [width, depth, .5 * height]
        floor.material = ""
        floor.rgba[:] = [.43, .60, .77, 1.]
        spec.worldbody.add_geom(name="lower_floor", type=mj.mjtGeom.mjGEOM_PLANE,
                                pos=[0., 0., -height], size=[0., 0., .05], material="groundplane")
    for index, step in enumerate(terrain_steps):
        x, y = step["center_xy_m"]
        width, depth = step["half_size_xy_m"]
        height = step["height_m"]
        if not np.isfinite([x, y, width, depth, height]).all() or min(width, depth, height) <= 0:
            raise ValueError("invalid ground-relative terrain step")
        spec.worldbody.add_geom(name=f"terrain_step_{index}", type=mj.mjtGeom.mjGEOM_BOX,
                                pos=[x, y, .5 * height], size=[width, depth, .5 * height],
                                rgba=[.37, .56, .70, 1.])
    for actuator in spec.actuators:
        # A simple, torque-limited preview controller; policy replay uses MOZI's BAM instead.
        actuator.set_to_position(kp=kp, kv=.4)
        actuator.forcelimited = True
        actuator.forcerange = (-torque_limit, torque_limit)
        actuator.ctrllimited = True
        actuator.ctrlrange = spec.joint(actuator.target).range
    return spec


def preview(upstream, *, steps, viewer=False):
    """Hold zero HOME and sweep the head with a simulated position servo, not a policy."""
    model = position_scene(upstream).compile()
    data = mj.MjData(model)
    if model.nu != JOINT_COUNT or (model.jnt_type == mj.mjtJoint.mjJNT_HINGE).sum() != JOINT_COUNT:
        raise ValueError(f"expected {JOINT_COUNT} actuated hinges in {MODEL_ID}")

    root = model.joint("trunk_freejoint").qposadr.item()
    head = model.joint("head").qposadr.item()
    head_actuator = model.actuator("head").id
    trunk = model.body("trunk").id
    # The official scene puts the free joint at z=0. Place both soles above the floor.
    mj.mj_forward(model, data)
    data.qpos[root + 2] += .001 - min(data.site(n).xpos[2] for n in ("left_foot", "right_foot"))
    mj.mj_forward(model, data)

    view = nullcontext()
    if viewer:
        from mujoco.viewer import launch_passive

        view = launch_passive(model, data)

    completed, finite, fell = 0, True, False
    head_min = head_max = float(data.qpos[head])
    timestep = model.opt.timestep
    with view as window:
        if window is not None:
            with window.lock():
                window.cam.lookat[:] = data.xpos[trunk]
                window.cam.distance = .8
        for _ in range(steps):
            if window is not None:
                if not window.is_running():
                    break
                started = time.monotonic()
            data.ctrl[head_actuator] = .25 * math.sin(math.pi * data.time)
            mj.mj_step(model, data)
            completed += 1
            finite = (np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()
                      and not data.warning.number.any())
            if not finite:
                break
            head_min = min(head_min, float(data.qpos[head]))
            head_max = max(head_max, float(data.qpos[head]))
            fell = data.qpos[root + 2] < .09 or data.xmat[trunk, 8] < .35
            if window is not None:
                window.sync()
                time.sleep(max(0., timestep - (time.monotonic() - started)))
            if fell:
                break
        if window is not None:
            while window.is_running():
                window.sync()
                time.sleep(1 / 60)

    return dict(robot=MODEL_ID, controller="position_preview", actuators=model.nu,
                steps=completed, expected_steps=steps, simulated_s=completed * timestep,
                finite=bool(finite), fell=bool(fell),
                root_height_m=float(data.qpos[root + 2]) if finite else None,
                head_range_rad=[head_min, head_max])


def replay_policy(upstream, policy, steps, viewer):
    """Use the pinned MOZI runner's validation and BAM, separate from tracking-v1."""
    command = [sys.executable, str(upstream / "tools/sim2sim.py"), "--policy", str(policy),
               "--xml", str(xml_path(upstream).resolve())]
    if not viewer:
        command.append("--headless")
    if steps is not None:
        command.extend(("--steps", str(steps)))
    return subprocess.run(command, cwd=upstream, check=False).returncode
