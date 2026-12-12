"""保留 BAM 延迟、摩擦和结构形变的训练教师。分支只读原轨迹。"""
from copy import copy, deepcopy

import numpy as np

from .mozi_mocap_train import LIMIT


def fork_episode(body):
    """在控制帧边界分叉。复制求解器约束力，避免重新 forward 改变摩擦历史。"""
    if body.drive is None:
        raise ValueError("需要 BAM 舵机模型")
    return _fork(body, copy(body.scene.model))


def _fork(body, model):
    branch = copy(body)
    branch.scene = copy(body.scene)
    branch.scene.model = model
    branch.data = copy(body.data)
    branch.history = deepcopy(body.history)
    branch.flex = deepcopy(body.flex)
    for field in ("previous", "previous_feet", "feet_on_floor", "target", "inverse", "relative"):
        setattr(branch, field, getattr(body, field).copy())
    for field in ("stride_feedback", "speed_recovery", "phase_lead", "previous_heading"):
        if hasattr(body, field):
            setattr(branch, field, deepcopy(getattr(body, field)))
    drive = branch.drive = copy(body.drive)
    drive.rng = deepcopy(body.drive.rng)
    drive.queue = deepcopy(body.drive.queue)
    motor = drive.controller = copy(body.drive.controller)
    motor.data, motor.model = branch.data, branch.scene.model
    for key in ("q_target", "q_target_smooth", "_prev_motor_torque"):
        setattr(motor, key, getattr(motor, key).copy())
    return branch


def balance_basis(body):
    """按实际关节轴确定双侧髋、踝的旋转方向。"""
    s, d = body.scene, body.data
    axes = d.xmat[s.trunk].reshape(3, 3)
    basis = np.zeros((4, s.model.nu))
    for i, name in enumerate(("ankle_roll", "ankle_pitch", "hip_roll", "hip_pitch")):
        for side in ("left", "right"):
            actuator = s.model.actuator(f"{side}_{name}").id
            joint = s.model.actuator_trnid[actuator, 0]
            basis[i, actuator] = np.sign(d.xaxis[joint] @ axes[:, i % 2])
    return basis


def tracking_cost(body):
    """在原始计分轨迹上估算机身倾斜、速度和落脚时序误差。"""
    s, d, clip, t = body.scene, body.data, body.clip, body.tick
    tilt = d.xmat[s.trunk, 6:9] - clip.up[t]
    drift = d.qpos[:3] - clip.qpos[t, :3]
    rate = d.qvel[:6] - clip.qvel[t, :6]
    predicted = drift[:2] + .12 * rate[:2]
    mismatch = np.count_nonzero(body.feet_on_floor != clip.stance[t])
    return (8. * (tilt @ tilt) + .035 * (rate[3:5] @ rate[3:5])
            + 75. * (predicted @ predicted) + .8 * (rate[:2] @ rate[:2])
            + 240. * drift[2]**2 + .06 * mismatch + .2 * body.contact_streak)


def choose_offset(body, obs, policy, candidates, horizon):
    """只在分叉中试算，返回一组动作残差，执行时仍由原环境推进。"""
    if horizon < 1 or body.tick + horizon >= len(body.clip.qpos):
        raise ValueError("预测步数超出片段")
    if body.drive is None:
        raise ValueError("需要 BAM 舵机模型")
    candidates = np.asarray(candidates)
    if (candidates.ndim != 2 or len(candidates) == 0 or candidates.shape[1] != body.scene.model.nu
            or not np.isfinite(candidates).all()):
        raise ValueError("需要有限的逐关节修正量")
    # 同一控制帧的候选串行试算。BAM 仅改写这两项模型数组，逐个恢复。
    model = copy(body.scene.model)
    scores = []
    for offset in candidates:
        model.dof_frictionloss[:] = body.scene.model.dof_frictionloss
        model.dof_damping[:] = body.scene.model.dof_damping
        branch, x = _fork(body, model), obs
        score = 0.
        for i in range(horizon):
            action = np.clip(policy(x) + offset, -LIMIT, LIMIT)
            _, failure, _ = branch.step(action)
            if failure is not None:
                score += 1000. * (horizon - i)
                break
            score += (i + 1) * tracking_cost(branch)
            if i + 1 < horizon:
                x = branch.observation()
        scores.append(score)
    return candidates[int(np.argmin(scores))].copy()


def balance_candidates(body, previous, *, mixed=True):
    """保留原策略和衰减后的上次修正，再试算双向的髋、踝调整。"""
    basis = balance_basis(body)
    if mixed:
        basis[:2] -= .55 * basis[2:]
    return np.vstack([np.zeros(body.scene.model.nu), .78 * previous, .06 * basis, -.06 * basis])
