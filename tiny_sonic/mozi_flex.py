"""腿部塑料支架的等效扭转柔性。参数是仿真假设，未用实物标定。"""
from dataclasses import asdict, dataclass
from math import cos, exp, pi, sin, sqrt
from zlib import crc32

import mujoco as mj
import numpy as np


@dataclass(frozen=True)
class FlexProfile:
    stiffness_nm_rad: float
    frequency_hz: float
    damping_ratio: float
    load_noise_fraction: float
    max_angle_deg: float = 3.0


PROFILES = {
    "light": FlexProfile(120., 22., .30, .06),
    "soft": FlexProfile(60., 15., .20, .12),
}
MODES = ("rigid", *PROFILES, "random")
LEG_JOINTS = ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle_pitch", "ankle_roll")


def describe_flex(mode, seed):
    return dict(mode=mode, seed=seed, calibrated=False, joints=list(LEG_JOINTS),
                profiles={k: asdict(v) for k, v in PROFILES.items()},
                mixture=dict(rigid=.2, light=.4, soft=.4) if mode == "random" else None)


def case_seed(seed, name, start):
    # 跨进程、跨检查点复用同一条扰动序列，与任务调度顺序无关。
    return np.random.SeedSequence([seed, crc32(name.encode("utf-8")), start])


class LegFlex:
    """每个物理子步用实测驱动力矩更新弹性形变，位移反馈到下一子步。"""

    def __init__(self, model, mode, seed):
        if mode not in MODES:
            raise ValueError("未知的结构柔性设置")
        self.ids = np.array([model.actuator(f"{side}_{joint}").id
                             for side in ("right", "left") for joint in LEG_JOINTS])
        if not np.allclose(model.actuator_gear[self.ids, 0], 1.):
            raise ValueError("结构柔性模型要求关节与驱动器传动比为 1")
        self.dt = float(model.opt.timestep)
        self.rng = np.random.default_rng(seed)
        self.mode = mode

    def reset(self):
        self.actual = self.mode
        if self.mode == "random":
            self.actual = str(self.rng.choice(("rigid", "light", "soft"), p=(.2, .4, .4)))
        self.angle = np.zeros(len(self.ids))
        self.velocity = np.zeros_like(self.angle)
        self.peak = self.energy = self.change = 0.
        self.count = self.clipped = 0
        if self.actual == "rigid":
            return
        p = PROFILES[self.actual]
        omega = 2 * pi * p.frequency_hz
        decay = omega * p.damping_ratio
        damped = omega * sqrt(1. - p.damping_ratio**2)
        # 常值载荷下二阶振子的解析离散解，避免显式欧拉积分发散。
        e = exp(-decay * self.dt)
        c = e * cos(damped * self.dt)
        b = e * sin(damped * self.dt) / damped
        self.matrix = c + decay*b, b, -omega**2*b, c - decay*b
        self.noise = p.load_noise_fraction
        self.compliance = 1. / p.stiffness_nm_rad
        self.bound = np.deg2rad(p.max_angle_deg)

    def advance(self, torque):
        # 白噪声只作为负载相关的激励，经阻尼振子后形成有时间相关性的抖动。
        target = self.compliance * torque * (1. + self.noise * self.rng.standard_normal(len(self.ids)))
        a, b, c, d = self.matrix
        delta = self.angle - target
        angle = target + a*delta + b*self.velocity
        velocity = c*delta + d*self.velocity
        hit = np.abs(angle) > self.bound
        if hit.any():
            self.clipped += int(hit.sum())
            angle = np.clip(angle, -self.bound, self.bound)
            velocity[hit] = 0.
        diff = angle - self.angle
        self.change += float(diff @ diff)
        self.energy += float(angle @ angle)
        self.peak = max(self.peak, float(np.max(np.abs(angle))))
        self.count += len(angle)
        self.angle, self.velocity = angle, velocity

    def step(self, scene, data):
        if self.actual == "rigid":
            mj.mj_step(scene.model, data, nstep=scene.substeps)
            return
        nominal = data.ctrl[self.ids].copy()
        lo, hi = scene.lower[self.ids], scene.upper[self.ids]
        for _ in range(scene.substeps):
            # 中间支架沿输出力矩的反方向让位，不能累加到上一子步的目标上。
            data.ctrl[self.ids] = np.clip(nominal - self.angle, lo, hi)
            mj.mj_step(scene.model, data)
            self.advance(data.actuator_force[self.ids])

    def metrics(self):
        return dict(mode=self.actual, samples=self.count,
                    rms_deg=float(np.rad2deg(sqrt(self.energy / max(1, self.count)))),
                    peak_deg=float(np.rad2deg(self.peak)), clipped=self.clipped,
                    step_rms_deg=float(np.rad2deg(sqrt(self.change / max(1, self.count)))))
