"""复用固定版本 MOZI 原生 MuJoCo 回放器及 SuperMimic 标定配置。"""
from collections import deque
from functools import lru_cache
from hashlib import sha256
from importlib.util import module_from_spec, spec_from_file_location
import json
import runpy
import sys
from types import SimpleNamespace

import mujoco as mj
import numpy as np

from .upstream import PINS, pinned
from .mozi_robot import metadata, xml_path


ACTUATORS = ("position", "bam-no-delay", "bam", "bam-random")


@lru_cache(maxsize=4)
def calibration(upstream):
    root = pinned("mozi_rl", upstream)
    # 只载入上游配置包和纯 NumPy 回放器，不导入策略或修改全局搜索路径。
    key = "_mozi_configs_" + sha256(str(root).encode("utf-8")).hexdigest()[:16]
    path = root / "rl/tasks/supermimic/configs"
    spec = spec_from_file_location(key, path / "__init__.py")
    package = module_from_spec(spec)
    sys.modules[key] = package
    spec.loader.exec_module(package)
    cfg = package.ACTUATOR
    sim = runpy.run_path(str(root / "tools/sim2sim.py"))
    assets = sys.modules[key + ".asset_cfg"]
    raw = cfg.bam_json_path.read_bytes()
    params = json.loads(raw)
    if (params["model"], params["actuator"], sim["DT"], sim["DECIMATION"]) != (
            "m6", "hd1910M", assets.DT, assets.DECIMATION):
        raise ValueError("MOZI BAM 模型或控制周期不匹配")
    return SimpleNamespace(cfg=cfg, sim=sim, names=assets.TREE_JOINTS, xml=xml_path(root),
                           gains=package.kp_fw_per_tree_joint(), params=params,
                           digest=sha256(raw).hexdigest())


def describe_actuator(upstream, mode, seed):
    if mode not in ACTUATORS:
        raise ValueError(mode)
    if mode == "position":
        return dict(mode=mode, **metadata())
    c = calibration(upstream)
    return dict(mode=mode, seed=seed, upstream_revision=PINS["mozi_rl"][1],
                calibration_sha256=c.digest, model="hd1910M/m6", dt=c.sim["DT"],
                kp_fw=dict(zip(c.names, c.gains, strict=True)),
                training_config=c.cfg.to_dict(), **metadata())


def bam_model(profile):
    model, _ = profile.sim["build_mozi_model"](profile.xml, profile.params, profile.names)
    names = tuple(model.actuator(i).name for i in range(model.nu))
    if (names != profile.names or any(model.joint(n).id != model.actuator(n).trnid[0] for n in names)
            or model.actuator_ctrllimited.any() or not np.allclose(model.actuator_gear[:, 0], 1.)):
        raise ValueError("MOZI 关节顺序或力矩执行器与自训策略不一致")
    return model


class BamDrive:
    """角度指令经过延迟和支架形变后交给官方控制律，输出为力矩。"""

    def __init__(self, scene, data, seed):
        profile = scene.profile
        self.cfg = cfg = profile.cfg
        self.rng = np.random.default_rng(seed)
        self.mode = scene.actuator
        self.controller = profile.sim["BamM6Hd1910MController"](
            profile.params, profile.names, scene.model, data, kp_fw=profile.gains,
            vin=cfg.vin_nominal, vin_drop_gain=cfg.sag_nominal, vin_min=cfg.vin_min)
        self.queue = deque(maxlen=cfg.delay_max_lag + 1)
        self.dt = scene.model.opt.timestep * scene.integration_steps

    def reset(self):
        motor, cfg = self.controller, self.cfg
        q = motor.data.qpos[motor.qpos_ids]
        motor.reset(q)
        motor.data.ctrl[:] = 0.
        motor.model.dof_frictionloss[motor.dof_ids] = 0.
        motor.model.dof_damping[motor.dof_ids] = 0.
        self.queue.clear()
        self.queue.extend([q.copy()] * self.queue.maxlen)
        self.lag = 0 if self.mode == "bam-no-delay" else cfg.resolved_delay_nominal_lag()
        if self.mode == "bam-random":
            motor.vin = float(self.rng.uniform(*cfg.vin_range))
            motor.vin_drop_gain = float(self.rng.uniform(*cfg.sag_range))
            if self.rng.random() >= cfg.delay_nominal_prob:
                self.lag = int(self.rng.integers(cfg.delay_min_lag, cfg.delay_max_lag + 1))
        self.live = self.lag
        self.samples = self.delay_sum = self.peak = 0
        self.min_voltage = motor.vin

    def step(self, scene, target, flex):
        motor, cfg = self.controller, self.cfg
        data = motor.data
        lag = self.lag
        if self.mode == "bam-random":
            j = cfg.delay_step_jitter_max
            lag = int(np.clip(lag + self.rng.integers(-j, j + 1), cfg.delay_min_lag, cfg.delay_max_lag))
        bending = flex is not None and flex.actual != "rigid"
        if bending:
            lo, hi = scene.lower[flex.ids], scene.upper[flex.ids]
        for _ in range(scene.substeps):
            # 每个物理步延迟最多增加一步，禁止倒序重放更早的指令。
            self.live = min(self.live + 1, lag)
            self.queue.append(target)
            motor.q_target[:] = self.queue[-1 - self.live]
            if bending:
                motor.q_target[flex.ids] = np.clip(motor.q_target[flex.ids] - flex.angle, lo, hi)
            load = np.abs(motor._prev_motor_torque).sum()
            self.min_voltage = min(self.min_voltage, max(motor.vin_min, motor.vin - motor.vin_drop_gain * load))
            motor.update(self.dt)
            for _inner in range(scene.integration_steps):
                mj.mj_step(scene.model, data)
                if bending:
                    flex.advance(data.actuator_force[flex.ids])
            self.peak = max(self.peak, np.abs(data.actuator_force).max())
            self.samples += 1
            self.delay_sum += self.live

    def metrics(self):
        return dict(mode=self.mode, samples=self.samples, nominal_voltage=self.controller.vin,
                    sag_v_per_nm=self.controller.vin_drop_gain, min_voltage=float(self.min_voltage),
                    peak_nm=float(self.peak), base_delay_ms=self.lag * self.dt * 1000,
                    mean_delay_ms=self.delay_sum * self.dt * 1000 / max(self.samples, 1))
