"""在平地起步前处理机器人自身的几何交叠，碰撞检测始终开启。"""
from copy import copy

import mujoco as mj
import numpy as np

from .mozi_contact_reset import align_start


def body_contacts(scene, data):
    """返回机器人部件间的穿入，排除地面与台阶。"""
    return [(int(c.geom[0]), int(c.geom[1]), float(c.dist)) for c in data.contact
            if c.dist < 0. and all(g not in scene.support_geoms for g in c.geom)]


def clear_start(scene, data, support):
    """只改起步姿态。按有碰撞的肢体向外展开，必要时向中立位回退。"""
    model = scene.model
    initial = data.qpos.copy()
    first = body_contacts(scene, data)
    if not first:
        return initial, 0.
    data = copy(data)
    pose = initial.copy()
    sides = ("right", "left")
    arms = [[model.joint(f"{side}_{j}").id for j in ("shoulder_pitch", "shoulder_roll", "elbow")] for side in sides]
    hips = [model.joint(f"{side}_hip_roll").id for side in sides]
    legs = [model.joint(f"{side}_{j}").id for side in sides
            for j in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle_pitch", "ankle_roll")]

    def outward(joint, side):
        # 在中立位，用向下的连杆与转轴确定向外的关节正负号。
        return (1. if side else -1.) * np.sign(data.xaxis[joint, 0])

    data.qpos[:] = model.qpos0
    mj.mj_kinematics(model, data)
    sign = {j: outward(j, i) for i in range(2) for j in (hips[i], arms[i][1])}

    def collide():
        data.qpos[:] = pose
        align_start(scene, data, support, velocity=False)
        mj.mj_collision(model, data)
        return body_contacts(scene, data)

    def rotate(joint, value):
        qi = model.jnt_qposadr[joint]
        pose[qi] = np.clip(initial[qi] + sign[joint] * value, *model.jnt_range[joint])

    amounts = np.zeros(3)
    contacts = first
    for _ in range(60):
        groups = set()
        for a, b, _ in contacts:
            names = [model.geom(g).name for g in (a, b)]
            affected = [i for i, side in enumerate(sides)
                        if any(name.startswith(side) and ("shoulder" in name or "elbow" in name) for name in names)]
            groups.update(affected or [2])
        for i in groups:
            amounts[i] += .035
            joints = arms[i] if i < 2 else legs
            if amounts[i] < .55:
                for joint in ([arms[i][1]] if i < 2 else hips):
                    rotate(joint, amounts[i])
            else:
                qi = model.jnt_qposadr[joints]
                mix = min(1., (amounts[i] - .55) * 2.)
                pose[qi] = (1. - mix) * initial[qi] + mix * model.qpos0[qi]
        contacts = collide()
        if not contacts:
            return data.qpos.copy(), float(np.max(np.abs(data.qpos[7:] - initial[7:])))
    raise RuntimeError("当前起步姿态未能解除自碰撞")
