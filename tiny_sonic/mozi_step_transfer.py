"""把支撑时序转换为平地行走时的脚底方向、屈膝和移重参考。"""
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d
from scipy.spatial.transform import Rotation

from .mozi_mocap_reference import CONTROL_HZ
from .mozi_stance_heading import leg_axes, still_frames


def _smooth(values, sigma):
    return gaussian_filter1d(values, sigma, mode="nearest")


def transfer_curve(stance):
    """右支撑取正值，两腿相对机身向左摆，机身向承重的右脚移动。"""
    support = np.asarray(stance, dtype=bool)
    if support.ndim != 2 or support.shape[1] != 2 or not len(support) or not support.any(axis=1).all():
        raise ValueError("平地行走必须逐帧标明至少一只支撑脚")
    single = support[:, 0].astype(float) - support[:, 1]
    # 以两侧各约 0.14 秒平滑重心轨迹，预留一个控制周期补偿舵机延迟。
    curve = _smooth(single, .14 * CONTROL_HZ)
    return np.r_[curve[1:], curve[-1]]


def walk_targets(model, poses, velocity, stance, shift=.18):
    """构造待复核的控制目标，保留根部路线、上身动作和原始评分输入。"""
    q = np.array(poses, dtype=np.float64, copy=True)
    support = np.asarray(stance, dtype=bool)
    if (q.shape != (len(support), model.nq) or len(q) < 2 or not np.isfinite(q).all()
            or not np.isfinite(shift) or not 0 <= shift <= .4):
        raise ValueError("行走姿态或移重幅度不合法")
    transfer = transfer_curve(support)
    quiet = still_frames(velocity, support)
    if quiet.all():
        return q
    legs = leg_axes(model)
    trunk = Rotation.from_quat(q[:, [4, 5, 6, 3]])
    heading, pitch, roll = trunk.as_euler("ZYX").T
    # 深蹲和大角度俯身另需专门的支撑规划，此处平滑回到已校验的原目标。
    bend = q[:, legs[:, 3]].min(axis=1)
    ordinary = np.clip((1.4 - bend) / .50, 0., 1.) * np.clip((.85 - np.abs(pitch)) / .40, 0., 1.)
    mix = _smooth(ordinary, 5.)
    if quiet.any():
        x = np.minimum(distance_transform_edt(~quiet) / 10., 1.)
        mix *= x * x * (3. - 2. * x)
    for i, (ids, side) in enumerate(zip(legs, (-1., 1.), strict=True)):
        # 支撑期保留腿的前后摆动。摆动期以两侧着地时刻为端点，消除抬脚跳变。
        raw = q[:, ids]
        stride = _smooth(np.clip(raw[:, 0] + .5 * raw[:, 3] + pitch, -.44, .44), 2.)
        swing = ~support[:, i]
        lift = np.minimum(1., distance_transform_edt(swing) / (.16 * CONTROL_HZ))
        lift = _smooth(lift**2 * (3. - 2. * lift), 1.2)
        knee = .34 + .61 * lift
        hip = -.5 * knee - pitch + .80 * stride
        lateral = -roll + side * .008 + shift * transfer
        # 保留部分转身朝向，限制跟随原内八的幅度。最后三级旋转使鞋底与地面平行。
        yaw_offset = _smooth(np.clip(raw[:, 2], -.42, .42), 3.) * .32
        level = Rotation.from_euler("z", (heading + yaw_offset)[:, None])
        upper = trunk * Rotation.from_euler("YX", np.column_stack((hip, lateral)))
        yaw, flexion, ankle_roll = (upper.inv() * level).as_euler("ZYX").T
        target = np.column_stack((hip, lateral, yaw, knee, flexion - knee, ankle_roll))
        q[:, ids] += mix[:, None] * (target - raw)
    return q


def project_walk(scene, poses, velocity, stance, *, shift=.38, blend=.75):
    """将移重目标与原控制参考混合，复核关节限速、碰撞和足底接触。"""
    from .mozi_self_collision import repair

    if not np.isfinite(blend) or not 0. <= blend <= 1.:
        raise ValueError("混合比例需在 0 到 1 之间")
    raw = np.asarray(poses, dtype=np.float64)
    candidate = walk_targets(scene.model, raw, velocity, stance, shift)
    target = raw + blend * (candidate - raw)
    result, stats = repair(scene, target, stance, passes=12)
    fixed = [0, 1, 3, 4, 5, 6]
    if not np.array_equal(result[:, fixed], raw[:, fixed]):
        raise ValueError("步态调整不能改变机身路线或朝向")
    stats.update(shift_rad=shift, blend=blend)
    return result, stats
