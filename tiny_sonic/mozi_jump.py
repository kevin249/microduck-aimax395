"""MOZI double-foot jump between two rigid platforms in MuJoCo."""
from threading import Event
import time

import mujoco as mj
import numpy as np

from .mozi import MODEL_ID, position_scene
from .mozi_jump_onnx import DT, HZ, JOINTS, SUBSTEPS, JumpSession, targets

GAP_M = .10
BOX_HALF_SIZE = (.16, .16, .06)
STABLE_SECONDS = .50
SIDES = ("right", "left")
BOX_NAMES = ("takeoff_box", "landing_box")
VIEW_SPEED = .5

def _platform_scene(upstream):
    spec = position_scene(upstream, kp=40., torque_limit=3.)
    spec.option.timestep = DT
    half_x, _, half_z = BOX_HALF_SIZE
    centers = (-(half_x + GAP_M / 2), half_x + GAP_M / 2)
    colors = ((.22, .44, .79, 1.), (.19, .65, .39, 1.))
    for name, x, color in zip(BOX_NAMES, centers, colors, strict=True):
        spec.worldbody.add_geom(name=name, type=mj.mjtGeom.mjGEOM_BOX, pos=(x, 0., half_z),
                                size=BOX_HALF_SIZE, friction=(1.2, .02, .001), condim=4, rgba=color)
    return spec.compile()


def _contacts(data, supports, feet, top):
    """Return top-contact bitmasks for both platforms and any forbidden contact."""
    masks = [0, 0]
    touched = invalid = False
    for contact in data.contact[:data.ncon]:
        a, b = contact.geom
        if b in supports:
            a, b = b, a
        if a not in supports:
            continue
        touched = True
        if a == supports[2] or b not in feet or abs(contact.frame[2]) < .7 or contact.pos[2] < top - .008:
            invalid = True  # ground, box side, or a non-foot body touching a box
        else:
            masks[supports.index(a)] |= 1 << feet.index(b)
    return masks, touched, invalid


def jump_gap(upstream, *, steps, viewer=False, onnx=None, speed=VIEW_SPEED):
    """Run a single jump and verify contact-free flight and a sustained two-foot landing."""
    runner = JumpSession(onnx) if onnx is not None else None
    model = _platform_scene(upstream)
    data = mj.MjData(model)
    if not viewer:
        return _run_jump(model, data, steps, runner=runner)

    from glfw import KEY_J
    from mujoco.viewer import launch_passive

    replay = Event()

    def on_key(key):
        if key == KEY_J:
            replay.set()

    # Position the robot before the viewer's first frame as well as before each replay.
    _reset_on_source(model, data)
    with launch_passive(model, data, key_callback=on_key) as window:
        with window.lock():
            window.cam.lookat[:] = (0., 0., .22)
            window.cam.distance = 1.15
            window.cam.azimuth = 90.
            window.cam.elevation = -17.
        while True:
            replay.clear()
            report = _run_jump(model, data, steps, window, runner=runner, speed=speed)
            print(f"MOZI gap jump {'passed' if report['passed'] else 'incomplete or failed'}; "
                  "press J to replay or close the window.", flush=True)
            while window.is_running() and not replay.is_set():
                window.sync()
                time.sleep(1 / 60)
            if not window.is_running():
                return report


def _reset_on_source(model, data):
    root = model.joint("trunk_freejoint").qposadr.item()
    soles = [model.site(f"{side}_foot").id for side in SIDES]
    source = model.geom(BOX_NAMES[0])
    mj.mj_resetData(model, data)
    data.qpos[root] = -.130504
    mj.mj_forward(model, data)
    data.qpos[root + 2] += source.pos[2] + source.size[2] + .0005 - data.site_xpos[soles, 2].min()
    mj.mj_forward(model, data)


def _run_jump(model, data, steps, window=None, *, runner=None, speed=VIEW_SPEED):
    _reset_on_source(model, data)
    root = model.joint("trunk_freejoint").qposadr.item()
    root_vel = model.joint("trunk_freejoint").dofadr.item()
    trunk = model.body("trunk").id
    actuators = [model.actuator(name).id for name in JOINTS]
    feet = tuple(model.geom(f"{side}_foot_collision_1").id for side in SIDES)
    soles = [model.site(f"{side}_foot").id for side in SIDES]
    supports = tuple(model.geom(n).id for n in (*BOX_NAMES, "floor"))
    source, target, _ = supports
    source_edge = model.geom_pos[source, 0] + model.geom_size[source, 0]
    target_edge = model.geom_pos[target, 0] - model.geom_size[target, 0]
    top = model.geom_pos[target, 2] + model.geom_size[target, 2]
    start_x, start_z = data.qpos[[root, root + 2]]

    takeoff = landing = None
    source_steps = stable_steps = 0
    completed = 0
    inferences = 0
    peak_z = start_z
    finite, invalid_contact = True, False
    start = next_frame = time.monotonic() if window is not None else None
    for _ in range(steps):
        if window is not None and not window.is_running():
            break
        if runner is None:
            q = targets(data.time)
        else:
            tick, substep = divmod(completed, SUBSTEPS)
            if substep == 0:
                block = runner.infer(tick)
                inferences += 1
            q = block[substep]
        data.ctrl[actuators] = q
        mj.mj_step(model, data)
        completed += 1
        finite = (np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()
                  and not data.warning.number.any())
        if not finite:
            break
        (on_source, on_target), touched, invalid = _contacts(data, supports, feet, top)
        invalid_contact |= invalid
        feet_x = data.site_xpos[soles, 0]
        if on_source == 3 and feet_x.max() <= source_edge and landing is None:
            source_steps += 1
        if source_steps >= round(.05 / DT) and landing is None:
            if not touched and takeoff is None:
                takeoff = completed
            elif touched and takeoff is not None:
                if on_target and not on_source and not invalid and feet_x.min() >= target_edge:
                    landing = completed
                else:
                    takeoff = None
        if (landing is not None and on_target == 3 and not on_source and not invalid
                and feet_x.min() >= target_edge and data.xmat[trunk, 8] >= .9):
            stable_steps += 1
        else:
            stable_steps = 0
        peak_z = max(peak_z, data.qpos[root + 2])
        if window is not None:
            deadline = start + completed * DT / speed
            if deadline >= next_frame or completed == steps:
                window.sync()
                next_frame = deadline + 1 / 60
            wait = deadline - time.monotonic()
            if wait > 0.:
                time.sleep(wait)

    flight = (landing - takeoff) * DT if landing is not None else None
    stable = stable_steps * DT
    passed = (finite and not invalid_contact and flight is not None and flight >= .08
              and stable >= STABLE_SECONDS and data.qpos[root] >= target_edge
              and np.linalg.norm(data.qvel[root_vel:root_vel + 3]) < .12 and completed == steps)
    report = dict(robot=MODEL_ID, controller="onnx_joint_jump" if runner else "scripted_joint_jump",
                gap_m=round(target_edge - source_edge, 9),
                box_height_m=float(top), steps=completed, expected_steps=steps, finite=bool(finite),
                invalid_contact=bool(invalid_contact), takeoff_s=takeoff * DT if takeoff is not None else None,
                landing_s=landing * DT if landing is not None else None, airborne_s=flight,
                rise_m=float(peak_z - start_z), displacement_m=float(data.qpos[root] - start_x) if finite else None,
                stable_landing_s=stable, passed=bool(passed))
    if runner is not None:
        report.update(model_sha256=runner.sha256, control_hz=HZ, inferences=inferences)
    return report