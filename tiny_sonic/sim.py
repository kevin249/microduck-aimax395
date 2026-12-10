"""Independent CPU MuJoCo + official BAM. Also used to record seed references."""
import math
import sys
import time

import mujoco as mj
import numpy as np
from bam.model import load_model
from bam.mujoco import MujocoController

from .contract import DT, HEAD, HOME, JOINTS, Clip, Observation


class Body:
    def __init__(self, upstream, seed=0):
        sys.path.insert(0, str(upstream / "src"))
        from mjlab_microduck import bam_servos

        scene = upstream / "src/mjlab_microduck/robot/microduck/scene_walk.xml"
        spec = mj.MjSpec.from_file(str(scene))
        acts = list(spec.actuators)
        names = [str(a.target) for a in acts]
        if set(names) != {*JOINTS, "mouth"} or len(names) != 15:
            raise ValueError(f"unexpected model actuator names: {names}")
        carrier, motors, _ = bam_servos.resolve_joint_models(
            names, "xl330", "m6", ((r"(left|right)_hip_pitch|(left|right)_knee|neck_pitch", "xl330m288t-MG"),),
            default_model=load_model(motor_name="xl330", model="m6"))
        carrier.actuator.kp = 200.0
        carrier.actuator.vin = 7.4
        carrier.actuator.max_current = None
        force = max(7.4 * motor.kt.value / motor.R.value for motor in motors)
        for a, name in zip(acts, names, strict=True):
            a.set_to_motor()
            a.forcelimited, a.ctrllimited = True, False
            a.forcerange, a.gear = (-force, force), [1, 0, 0, 0, 0, 0]
            joint = spec.joint(name)
            joint.damping = np.zeros((3, 1))
            joint.frictionloss = 0.0
            joint.solref_friction = (-5.0e4, -2.0e2)
            joint.solimp_friction = (.99, .9999, .001, .5, 2.)
        bam_servos.vectorize_parameters(carrier, motors)
        self.model = model = spec.compile()
        model.opt.timestep = .005
        self.data = data = mj.MjData(model)
        self.bam = MujocoController(carrier, [a.name for a in acts], model, data,
                                    vin_drop_gain=.1, vin_min=6.0)
        self.act_ids = [names.index(j) for j in JOINTS]
        self.mouth = names.index("mouth")
        self.qadr = [int(model.joint(j).qposadr[0]) for j in JOINTS]
        self.vadr = [int(model.joint(j).dofadr[0]) for j in JOINTS]
        self.limits = np.array([model.joint(j).range for j in JOINTS]).T
        self.trunk = model.body("trunk_base").id
        self.feet = [model.site(j).id for j in ("left_foot", "right_foot")]
        self.foot_geoms = [model.geom(j).id for j in ("left_foot_collision", "right_foot_collision")]
        self.floor = model.geom("floor").id
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        mj.mj_resetDataKeyframe(self.model, self.data, self.model.key("STAND").id)
        self.data.qpos[self.qadr] = HOME
        self.data.qpos[self.model.joint("mouth").qposadr[0]] = -math.pi / 36
        self.target = np.zeros(15)
        self.target[self.act_ids] = HOME
        self.target[self.mouth] = -math.pi / 36
        self.queue = np.tile(self.target, (7, 1))
        self.bam.q_target[:] = self.target
        self.qd_previous = np.zeros(len(JOINTS), dtype=np.float32)
        mj.mj_forward(self.model, self.data)

    def step(self, target):
        self.target[self.act_ids] = np.clip(target, *self.limits)
        self.qd_previous = self.data.qvel[self.vadr].copy()
        for _ in range(round(DT / self.model.opt.timestep)):
            self.queue[:-1] = self.queue[1:]
            self.queue[-1] = self.target
            self.bam.q_target[:] = self.queue[-1 - int(self.rng.integers(3, 7))]
            self.bam.update()
            mj.mj_step(self.model, self.data)
        mj.mj_forward(self.model, self.data)

    def sense(self):
        spatial = np.zeros(6)
        mj.mj_objectVelocity(self.model, self.data, mj.mjtObj.mjOBJ_BODY, self.trunk, spatial, 1)
        gravity = -self.data.xmat[self.trunk].reshape(3, 3)[2]
        return spatial[:3], gravity, self.data.qpos[self.qadr], self.qd_previous

    def reference(self):
        spatial = np.zeros(6)
        mj.mj_objectVelocity(self.model, self.data, mj.mjtObj.mjOBJ_BODY, self.trunk, spatial, 0)
        mat = self.data.xmat[self.trunk].reshape(3, 3)
        heading = math.atan2(mat[1, 0], mat[0, 0])
        c, s = math.cos(heading), math.sin(heading)
        x, y = spatial[3:5]
        return np.r_[self.data.qpos[self.qadr] - HOME, c*x + s*y, -s*x + c*y, spatial[2]]

    def fallen(self):
        return (not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all()
                or self.data.xpos[self.trunk, 2] < .07 or self.data.xmat[self.trunk, 8] < .75)

    def support(self):
        pairs = [set(c.geom) for c in self.data.contact[:self.data.ncon]]
        return np.array([{self.floor, foot} in pairs for foot in self.foot_geoms])


def session(path, *, metadata=True, threads=1):
    import onnxruntime as ort
    from .contract import ACTION_DIM, LAYOUT, OBS

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = threads
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
    for nodes, name, width in ((sess.get_inputs(), "obs", OBS), (sess.get_outputs(), "actions", ACTION_DIM)):
        if len(nodes) != 1 or (nodes[0].name, nodes[0].shape, nodes[0].type) != (name, [1, width], "tensor(float)"):
            raise ValueError(f"incompatible ONNX {name} contract")
    if metadata:
        from .contract import ACTION_LIMIT, ACTION_SCALE, HZ
        expected = dict(layout=LAYOUT, mouth="robot", control_hz=str(HZ), action_scale=str(ACTION_SCALE),
                        action_limit=str(ACTION_LIMIT), joints=",".join(JOINTS))
        meta = sess.get_modelmeta().custom_metadata_map
        if any(meta.get(key) != value for key, value in expected.items()):
            raise ValueError("ONNX has incompatible tracking-v1 metadata")
    return sess


def expert_action(body, expert, yaw, previous, scale):
    gyro, gravity, q, qd = body.sense()
    cmd = np.zeros(13, dtype=np.float32)
    cmd[5] = yaw
    pos = q - HOME
    if len(previous) == 15:
        mouth = body.model.joint("mouth")
        pos = np.insert(pos, 9, body.data.qpos[mouth.qposadr[0]])
        qd = np.insert(qd, 9, body.data.qvel[mouth.dofadr[0]])
        cmd = np.r_[cmd, -np.pi / 36]
    inp_vec = np.r_[gyro, gravity, pos, qd, previous, cmd].astype(np.float32)
    previous = expert.run(None, {"obs": inp_vec[None]})[0][0]
    if previous.shape not in {(14,), (15,)} or not np.isfinite(previous).all():
        raise RuntimeError("invalid expert output")
    return previous, scale * (np.delete(previous, 9) if len(previous) == 15 else previous)


def yaw_command(amplitude, k):
    return amplitude * np.sin(np.pi * np.clip((k * DT - .5) / 2.0, 0, 1)) ** 2


def record(body, amplitude, expert, scale=.9):
    """Record achieved state. Expert must be a stateless official 61→14 or 65→15 ONNX."""
    body.reset()
    inp, = expert.get_inputs()
    out, = expert.get_outputs()
    if inp.name != "obs" or (inp.shape[-1], out.shape[-1]) not in {(61, 14), (65, 15)}:
        raise ValueError("expert must be a stateless official 61→14 or 65→15 model")
    previous = np.zeros(out.shape[-1], dtype=np.float32)
    rows = []
    for k in range(180):
        rows.append(body.reference())
        previous, action = expert_action(body, expert, yaw_command(amplitude, k), previous, scale)
        body.step(HOME + action)
        if body.fallen():
            raise RuntimeError(f"reference source fell at tick {k}; use a compatible standing expert")
    clip = Clip(rows)
    if np.max(np.sign(amplitude) * clip.frames[:, HEAD]) < abs(amplitude) * .4:
        raise RuntimeError("recorded head barely moved; check expert and BAM setup")
    return clip


def replay(body, clip, infer, viewer=None):
    body.reset()
    obs = Observation()
    err, tracks, last_feet, slip = [], [], body.data.site_xpos[body.feet, :2].copy(), np.zeros(2)
    contact = body.support()
    steps = 0
    fallen = False
    for k in range(len(clip.frames)):
        frame_start = time.monotonic() if viewer is not None else None
        q = body.data.qpos[body.qadr]
        tracks.append(float(q[HEAD] - HOME[HEAD]))
        err.append(abs(tracks[-1] - float(clip.at(k)[HEAD])))
        body.step(obs.accept(infer(obs.build(*body.sense(), clip, k))))
        steps += 1
        feet = body.data.site_xpos[body.feet, :2].copy()
        supported = body.support()
        slip += np.linalg.norm(feet - last_feet, axis=1) * (contact & supported)
        last_feet, contact = feet, supported
        if viewer is not None:
            if not viewer.is_running():
                break
            viewer.sync()
            wait = DT - (time.monotonic() - frame_start)
            if wait > 0:
                time.sleep(wait)
        if body.fallen():
            fallen = True
            break
    peak = int(np.argmax(np.abs(clip.frames[:, HEAD])))
    desired = float(clip.frames[peak, HEAD])
    actual = tracks[peak] if peak < len(tracks) else None
    return dict(steps=steps, expected_steps=len(clip.frames), fell=fallen, yaw_mae_rad=float(np.mean(err)),
                support_foot_slip_m=slip.tolist(), yaw_reference_peak_rad=desired,
                yaw_at_reference_peak_rad=actual, passed=(not fallen and steps == len(clip.frames)
                    and np.mean(err) <= .08 and float(slip.max()) <= .04 and actual is not None
                    and actual * desired > 0 and abs(actual) >= .50 * abs(desired)))