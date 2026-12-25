"""基于参考姿态和计划支撑的 BAM 重力前馈。仅在生成控制目标时使用。"""
from copy import copy

import mujoco as mj
import numpy as np

from .mozi_virtual_contact import ContactObserver, LoadModel


def settings(checkpoint=None, gravity=None, scale=None):
    """旧权重默认无前馈。复验与续训沿用检查点的动作语义。"""
    cfg = (checkpoint or {}).get("training_actuator", {})
    saved = (cfg.get("gravity_compensation", False), cfg.get("residual_scale", 1.))
    result = (saved[0] if gravity is None else gravity, saved[1] if scale is None else scale)
    if not isinstance(result[0], bool) or not 0. < result[1] <= 1.:
        raise ValueError("重力补偿开关或残差缩放无效，缩放必须在 (0, 1] 内")
    if checkpoint is not None and result != saved:
        raise ValueError("复验或续训不得更改重力补偿和残差缩放，请用 --init 新开训练")
    return result


def support(stance, xy, com, forward):
    """按重心在两脚连线上的投影分配载荷，压力点限于脚掌内部。"""
    count = int(stance.sum())
    if count == 0:
        raise ValueError("重力补偿需要至少一只计划支撑脚")
    if count == 1:
        shares = stance.astype(float)
    else:
        axis = xy[0] - xy[1]
        norm = axis @ axis
        right = np.clip((com - xy[1]) @ axis / norm, 0., 1.) if norm > 1.e-10 else .5
        shares = np.array([right, 1. - right])
    return shares, pressure_points(shares, xy, com, forward)


def pressure_points(shares, xy, com, forward):
    delta = com - shares @ xy
    front = forward / np.maximum(np.linalg.norm(forward, axis=1, keepdims=True), 1.e-9)
    side = front[:, ::-1] * [-1., 1.]
    points = (xy + front * np.clip(front @ delta, -.04, .04)[:, None]
              + side * np.clip(side @ delta, -.018, .018)[:, None])
    return points


def checkpoint_load_model(state, model):
    cfg = state.get("training_actuator", {})
    if not cfg.get("dynamic_gravity", False):
        return None
    if (not isinstance(model, LoadModel) or cfg.get("load_model_sha256") != model.digest
            or settings(state) != (True, 1.) or cfg.get("contact_observation") != "virtual"):
        raise ValueError("动态重力补偿需要匹配的载荷模型、虚拟触地和完整残差")
    return model


def dynamic_gain(state=None, requested=None):
    saved = (state or {}).get("training_actuator", {}).get("dynamic_gain", 1.)
    gain = saved if requested is None else requested
    if not 0. < gain <= 1. or (state is not None and saved != gain):
        raise ValueError("动态补偿系数必须在 (0, 1] 内且与原检查点一致")
    return gain


class LoadBlend:
    """50 Hz 因果滤波。两脚均卸载时保留上次分配比例并渐退补偿。"""
    def __init__(self):
        self.right = .5
        self.strength = 0.

    def step(self, loads):
        total = float(np.sum(loads))
        valid = np.isfinite(total) and np.all(loads >= 0.) and total >= .15
        if valid:
            self.right += float(np.clip(.5 * (loads[0] / total - self.right), -.20, .20))
        target = min(1., total / .6) if valid else 0.
        self.strength += float(np.clip(target-self.strength, -.20, .20))
        return np.array([self.right, 1.-self.right])


class DynamicGravity:
    """每个环境独立维护历史。载荷来自本拍的伺服与 IMU，姿态来自下一拍参考。"""
    max_step = .025

    def __init__(self, scene, motor, model, limit, strength=1.):
        if not isinstance(model, LoadModel):
            raise ValueError("需要连续载荷回归权重")
        self.observer = ContactObserver(scene, model)
        self.blend = LoadBlend()
        self.data = mj.MjData(scene.model)
        self.jac = np.empty((3, scene.model.nv))
        # 与静态组一致，按标称电压换算，不能读取上一回合随机化的电压。
        self.gain = position_gain(motor, scene.model, scene.profile.cfg.vin_nominal)
        # 仅计机器人子树。移动障碍有自己的质量和质心。
        self.weight = -scene.model.opt.gravity[2] * scene.model.body_subtreemass[scene.trunk]
        self.offset = np.zeros(scene.model.nu)
        self.limit = limit
        self.strength = dynamic_gain(requested=strength)
        self.tick = None

    def step(self, body, pose):
        if self.tick != body.tick:
            self.loads = self.observer.predict(body)
            self.shares = self.blend.step(self.loads)
            raw = gravity_angles(body.scene, self.data, pose, self.jac, self.gain, self.weight,
                                 shares=self.shares)
            target = np.clip(self.strength * self.blend.strength * raw, -self.limit, self.limit)
            self.offset += np.clip(target - self.offset, -self.max_step, self.max_step)
            self.tick = body.tick
        return self.offset


def position_gain(motor, m, voltage):
    gain = motor.kt * voltage / motor.R * motor.kp_fw * motor.ERROR_GAIN * motor.ERROR_GAIN_RATIO
    if (not np.array_equal(motor.act_ids, np.arange(m.nu)) or not np.isfinite(gain).all()
            or np.any(gain <= 0)):
        raise ValueError("BAM 关节增益或顺序不正确")
    return gain


def gravity_angles(scene, d, pose, jac, gain, weight, *, stance=None, shares=None):
    m = scene.model
    d.qpos[:] = pose
    mj.mj_kinematics(m, d)
    mj.mj_comPos(m, d)
    mj.mj_comVel(m, d)
    mj.mj_rne(m, d, 0, d.qfrc_bias)
    tau = d.qfrc_bias.copy()
    xyz = d.site_xpos[scene.sites].copy()
    front = d.site_xmat[scene.sites].reshape(2, 3, 3)[:, :2, 0]
    if shares is None:
        shares, xyz[:, :2] = support(stance, xyz[:, :2], d.subtree_com[scene.trunk, :2], front)
    else:
        xyz[:, :2] = pressure_points(shares, xyz[:, :2], d.subtree_com[scene.trunk, :2], front)
    for j, share in enumerate(shares):
        if share:
            mj.mj_jac(m, d, jac, None, xyz[j], m.site_bodyid[scene.sites[j]])
            tau -= jac[2] * (share * weight)
    return tau[scene.dids] / gain


def prepare_gravity(scene, clips, limit):
    """一次预计算。以独立零速度状态求重力，禁止读取策略的实际接触或轨迹。"""
    from .mozi_bam import BamDrive

    if scene.profile is None or not np.isfinite(limit) or limit <= 0:
        raise ValueError("重力前馈需要 BAM 模型及有效的角度上限")
    m = scene.model
    d = mj.MjData(m)
    motor = BamDrive(scene, d, 0).controller
    gain = position_gain(motor, m, scene.profile.cfg.vin_nominal)
    jac = np.empty((3, m.nv))
    weight = -m.opt.gravity[2] * m.body_subtreemass[scene.trunk]
    for clip in clips:
        poses = clip.control_pose if clip.control_pose is not None else clip.qpos
        if clip.stance is None or clip.stance.shape != (len(poses), 2):
            raise ValueError("重力前馈需要双足支撑标记")
        offsets = np.empty((len(poses), m.nu))
        for i, pose in enumerate(poses):
            offsets[i] = gravity_angles(scene, d, pose, jac, gain, weight, stance=clip.stance[i])
        if not np.isfinite(offsets).all():
            raise ValueError(f"重力前馈含非有限值 {clip.name}")
        clip.gravity_offset = np.clip(offsets, -limit, limit)


def configured(clip, control, load_model=None, strength=1.):
    """共用只读参考数据，不让同批复验的不同权重串用补偿。"""
    gravity, scale = control
    if load_model is not None and (not gravity or scale != 1.):
        raise ValueError("动态重力补偿必须保留完整残差")
    if gravity and load_model is None and clip.gravity_offset is None:
        raise ValueError("没有为当前参考计算重力前馈")
    view = copy(clip)
    view.gravity_offset = clip.gravity_offset if gravity and load_model is None else None
    view.load_model = load_model
    view.dynamic_gain = dynamic_gain(requested=strength)
    view.residual_scale = scale
    return view
