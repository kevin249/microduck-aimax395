"""Record and independently replay the fixed-gap MOZI residual tracking task."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .mozi_jump import SIDES, BOX_NAMES, _contacts, _platform_scene, _reset_on_source
from .mozi_jump_onnx import DT, SUBSTEPS, HZ, reference_blocks
from .mozi_robot import VARIANT, metadata
from .upstream import PINS, pinned

LAYOUT = "mozi-gap-track-v2"
TICKS = 150
JOINTS = ("head",) + tuple(f"{side}_{joint}" for side in SIDES for joint in (
    "shoulder_pitch", "shoulder_roll", "elbow", "hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle_pitch", "ankle_roll"))
ACTIVE = np.array([JOINTS.index(name) for name in (
    "right_hip_pitch", "right_knee", "right_ankle_pitch", "right_shoulder_pitch",
    "left_hip_pitch", "left_knee", "left_ankle_pitch", "left_shoulder_pitch")])
N = len(JOINTS)
LIMIT = .03  # Residual in radians, not a real-robot safety envelope.
PROP = 4 * (6 + 3 * N)
OFFSETS = np.array([0, 1, 3, 6, 12])
OBS = PROP + 5 * (N + 2) + 1
META = dict(layout=LAYOUT, joints=",".join(JOINTS), control_hz=str(HZ), residual_limit_rad=str(LIMIT),
            history="measured_minus_reference")
RECORD_META = dict(**META, upstream=PINS["mozi_rl"][1], mujoco=mj.__version__)
if VARIANT != "v1":
    RECORD_META.update(metadata())
STATE = 6 + 2 * N


def new(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(data)


class Reference:
    def __init__(self, path):
        data = Path(path).read_bytes()
        self.digest = sha256(data).hexdigest()
        obj = json.loads(data)
        if obj.get("metadata") != RECORD_META:
            raise ValueError("incompatible MOZI reference metadata")
        self.state = self._array(obj, "state", (TICKS + 1, STATE))
        self.root = self._array(obj, "root", (TICKS + 1, 5))  # xyz, vx, vz
        self.commands = self._array(obj, "commands", (TICKS, SUBSTEPS, N))
        self.contacts = self._array(obj, "contacts", (TICKS + 1, 2))
        self.features = np.column_stack((self.state[:, 6:6 + N], self.root[:, 2], self.root[:, 3]))

    @staticmethod
    def _array(obj, key, shape):
        value = np.asarray(obj[key], np.float32)
        if value.shape != shape or not np.isfinite(value).all():
            raise ValueError(f"invalid MOZI reference {key}; expected finite {shape}")
        return value


class Physics:
    def __init__(self, upstream):
        self.model = m = _platform_scene(upstream)
        self.data = d = mj.MjData(m)
        self.act = [m.actuator(n).id for n in JOINTS]
        self.q = [m.joint(n).qposadr.item() for n in JOINTS]
        self.v = [m.joint(n).dofadr.item() for n in JOINTS]
        self.lo, self.hi = m.actuator_ctrlrange[self.act].T
        joint = m.joint("trunk_freejoint")
        self.base, self.vel = joint.qposadr.item(), joint.dofadr.item()
        self.trunk = m.body("trunk").id
        self.feet = tuple(m.geom(f"{side}_foot_collision_1").id for side in SIDES)
        self.soles = [m.site(f"{side}_foot").id for side in SIDES]
        self.supports = tuple(m.geom(n).id for n in (*BOX_NAMES, "floor"))
        src, dst = self.supports[:2]
        self.source_edge = m.geom_pos[src, 0] + m.geom_size[src, 0]
        self.target_edge = m.geom_pos[dst, 0] - m.geom_size[dst, 0]
        self.top = m.geom_pos[dst, 2] + m.geom_size[dst, 2]
        self.reset()

    def reset(self, perturb=None):
        d, m = self.data, self.model
        _reset_on_source(m, d)
        dx, dy, friction, impulse = (0., 0., 1., 0.) if perturb is None else perturb
        d.qpos[self.base:self.base + 2] += (dx, dy)
        m.geom_friction[list(self.supports[:2]), 0] = 1.2 * friction
        self.push = impulse
        mj.mj_forward(m, d)
        self.steps = self.supported = self.stable = 0
        self.takeoff = self.landing = None
        self.bad = self.failed = False
        self.masks = [0, 0]

    def sense(self):
        d = self.data
        return np.r_[d.qvel[self.vel + 3:self.vel + 6], -d.xmat[self.trunk, 6:9],
                     d.qpos[self.q], d.qvel[self.v]].astype(np.float32)

    def root(self):
        return np.r_[self.data.qpos[self.base:self.base + 3], self.data.qvel[[self.vel, self.vel + 2]]]

    def step(self, block, residual):
        d, m = self.data, self.model
        for q in block:
            d.ctrl[self.act] = np.clip(q + residual, self.lo, self.hi)
            d.xfrc_applied[self.trunk, 0] = self.push if 151 <= self.steps < 161 else 0.
            mj.mj_step(m, d)
            self.steps += 1
            if not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all() or d.warning.number.any():
                self.failed = True
                return
            self.masks, touched, invalid = _contacts(d, self.supports, self.feet, self.top)
            self.bad |= invalid
            src, dst = self.masks
            x = d.site_xpos[self.soles, 0]
            if src == 3 and x.max() <= self.source_edge and self.landing is None:
                self.supported += 1
            if self.supported >= round(.05 / DT) and self.landing is None:
                if not touched and self.takeoff is None:
                    self.takeoff = self.steps
                elif touched and self.takeoff is not None:
                    if dst and not src and not invalid and x.min() >= self.target_edge:
                        self.landing = self.steps
                    else:
                        self.takeoff = None
            upright = d.xmat[self.trunk, 8]
            if self.landing is not None and dst == 3 and not src and not invalid and x.min() >= self.target_edge and upright >= .9:
                self.stable += 1
            else:
                self.stable = 0
            if upright < .35 or d.qpos[self.base + 2] < self.top + .05:
                self.failed = True
                return

    def report(self):
        flight = (self.landing - self.takeoff) * DT if self.landing is not None else 0.
        stable = self.stable * DT
        d = self.data
        passed = (self.steps == TICKS * SUBSTEPS and not self.failed and not self.bad and flight >= .08
                  and stable >= .5 and d.qpos[self.base] >= self.target_edge
                  and np.linalg.norm(d.qvel[self.vel:self.vel + 3]) < .12)
        return dict(passed=bool(passed), steps=self.steps, airborne_s=flight, stable_landing_s=stable,
                    invalid_contact=bool(self.bad), fell=bool(self.failed),
                    root_x_m=float(d.qpos[self.base]) if not self.failed else None)


def record(upstream, path):
    body = Physics(upstream)
    source = reference_blocks()
    commands = np.zeros((TICKS, SUBSTEPS, N), np.float32)
    commands[:, :, ACTIVE] = source[np.minimum(np.arange(TICKS), len(source) - 1)]
    states, roots, contacts = [body.sense()], [body.root()], [body.masks]
    for block in commands:
        body.step(block, np.zeros(N))
        if body.failed:
            raise RuntimeError("reference jump fell")
        states.append(body.sense())
        roots.append(body.root())
        contacts.append(body.masks)
    report = body.report()
    if not report["passed"]:
        raise RuntimeError(f"refusing to record a failed jump: {report}")
    doc = dict(metadata=RECORD_META, state=np.array(states).tolist(), root=np.array(roots).tolist(),
               commands=commands.tolist(), contacts=contacts, acceptance=report)
    new(path, json.dumps(doc, separators=(",", ":"), allow_nan=False).encode())
    return report


class Observation:
    def __init__(self):
        self.previous = np.zeros(N, np.float32)
        self.history = None

    def build(self, state, reference, tick):
        frame = np.r_[state - reference.state[tick], self.previous]
        if self.history is None:
            self.history = np.tile(frame, (4, 1))
        else:
            self.history[:-1] = self.history[1:]
            self.history[-1] = frame
        future = reference.features[np.minimum(tick + OFFSETS, TICKS)].ravel()
        return np.r_[self.history.ravel(), future, tick / TICKS].astype(np.float32)


class Session:
    def __init__(self, path, reference):
        import onnxruntime as ort

        binary = Path(path).read_bytes()
        self.digest = sha256(binary).hexdigest()
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(binary, options, providers=["CPUExecutionProvider"])
        for nodes, name, shape in ((self.session.get_inputs(), "obs", [1, OBS]),
                                   (self.session.get_outputs(), "residual", [1, N])):
            if len(nodes) != 1 or (nodes[0].name, nodes[0].shape, nodes[0].type) != (name, shape, "tensor(float)"):
                raise ValueError(f"invalid {LAYOUT} tensor {name}")
        meta = self.session.get_modelmeta().custom_metadata_map
        if any(meta.get(k) != v for k, v in dict(**META, reference_sha256=reference.digest).items()):
            raise ValueError(f"model metadata does not match {LAYOUT} and reference")

    def infer(self, obs):
        (action,) = self.session.run(["residual"], {"obs": obs[None]})
        if action.shape != (1, N) or not np.isfinite(action).all() or np.any(np.abs(action) > LIMIT + 1e-6):
            raise ValueError("invalid ONNX residual")
        return action[0]


def perturbation(rng, scale=1.):
    return tuple(rng.uniform(-1., 1., 4) * np.array([.018, .012, .22, 3.5]) * scale + [0., 0., 1., 0.])


def replay(body, reference, infer=None, perturb=None):
    body.reset(perturb)
    obs = Observation()
    for tick, block in enumerate(reference.commands):
        x = obs.build(body.sense(), reference, tick)
        action = obs.previous if infer is None else infer(x)
        body.step(block, action)
        obs.previous = action
        if body.failed:
            break
    return body.report()


def evaluate(upstream, reference, model, seeds, scale=.10):
    body = Physics(upstream)
    actor = Session(model, reference)
    nominal = replay(body, reference, actor.infer)
    cases = {}
    for seed in seeds:
        params = perturbation(np.random.default_rng(seed), scale)
        cases[str(seed)] = dict(baseline=replay(body, reference, perturb=params),
                                policy=replay(body, reference, actor.infer, params))
    baseline = sum(row["baseline"]["passed"] for row in cases.values())
    policy = sum(row["policy"]["passed"] for row in cases.values())
    return dict(layout=LAYOUT, model_sha256=actor.digest, reference_sha256=reference.digest, nominal=nominal,
                perturbation_scale=scale, baseline_passes=baseline, policy_passes=policy,
                scenarios=len(cases), cases=cases)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="mode", required=True)
    capture = sub.add_parser("record")
    capture.add_argument("reference", type=Path)
    check = sub.add_parser("evaluate")
    check.add_argument("reference", type=Path)
    check.add_argument("model", type=Path)
    check.add_argument("--report", type=Path)
    check.add_argument("--seeds", type=int, nargs="+", default=list(range(1001, 1021)))
    check.add_argument("--scale", type=float, default=.10)
    for p in (capture, check):
        p.add_argument("--upstream", type=Path)
    args = cli.parse_args()
    upstream = pinned("mozi_rl", args.upstream)
    if args.mode == "record":
        report = record(upstream, args.reference)
    else:
        if not np.isfinite(args.scale) or not 0 < args.scale <= 1:
            check.error("--scale must be in (0, 1]")
        report = evaluate(upstream, Reference(args.reference), args.model, args.seeds, args.scale)
        if args.report:
            new(args.report, json.dumps(report, indent=2, allow_nan=False).encode())
    print(json.dumps({k: v for k, v in report.items() if k != "cases"}, indent=2, allow_nan=False))
    if args.mode == "evaluate" and not report["nominal"]["passed"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
