"""静止双脚支撑时校正脚尖朝向，保留原始评分轨迹和机身路线。"""
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d, label
from scipy.spatial.transform import Rotation

from .mozi_mocap_reference import CONTROL_HZ


def still_frames(velocity, stance, seconds=.5):
    """只选连续双支撑、平面速度低且机身旋转小的停顿。"""
    velocity = np.asarray(velocity)
    stance = np.asarray(stance, dtype=bool)
    if (velocity.ndim != 2 or velocity.shape[1] < 6 or stance.shape != (len(velocity), 2)
            or not np.isfinite(velocity).all() or not np.isfinite(seconds) or seconds <= 0):
        raise ValueError("无效的速度、支撑标注或停顿长度")
    slow = (stance.all(axis=1) & (np.linalg.norm(velocity[:, :2], axis=1) < .04)
            & (np.linalg.norm(velocity[:, 3:6], axis=1) < .25))
    ids, _ = label(slow)
    return slow & (np.bincount(ids)[ids] >= int(np.ceil(seconds * CONTROL_HZ)))


def leg_axes(model):
    return np.array([[model.joint(f"{side}_{joint}").qposadr.item() for joint in
                      ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
                     for side in ("right", "left")])


def foot_inward(data, trunk, sites):
    """读正运动学结果，右、左脚相对躯干水平前向的内扣角，单位为度。"""
    forward = data.xmat[trunk].reshape(3, 3)[:, 0]
    feet = data.site_xmat[sites].reshape(2, 3, 3)[:, :, 0]
    delta = np.arctan2(feet[:, 1], feet[:, 0]) - np.arctan2(forward[1], forward[0])
    return np.degrees(np.arctan2(np.sin(delta), np.cos(delta))) * np.array([1., -1.])


def parallel_stance(model, poses, velocity, stance, ramp=15):
    """校正静止段的腿部姿态，交给后续避碰、限速与落地求解器复核。"""
    q = np.array(poses, dtype=np.float64, copy=True)
    mask = still_frames(velocity, stance)
    if (q.shape != (len(mask), model.nq) or not np.isfinite(q).all()
            or not isinstance(ramp, int) or ramp < 1):
        raise ValueError("需要与速度逐帧匹配的姿态及正的过渡帧数")
    if not mask.any():
        return q, mask
    # 平滑连接静止和运动姿态，过渡区外的动作不参与本步骤。
    u = np.maximum(0., 1. - distance_transform_edt(~mask) / ramp)
    mix = (u * u * (3. - 2. * u))[:, None]
    legs = leg_axes(model)
    trunk = Rotation.from_quat(q[:, [4, 5, 6, 3]])
    heading, pitch, roll = trunk.as_euler("ZYX").T
    level = Rotation.from_euler("z", heading[:, None])
    bend = gaussian_filter1d(q[:, legs[:, 3]].mean(axis=1), 3.)
    bend = np.clip(bend, .22, 1.95)
    for ids, side in zip(legs, (-1., 1.), strict=True):
        # 两侧屈膝量相同。按髋俯仰、侧摆、旋转、膝、踝俯仰、踝侧摆的轴序解算。
        hip = -.5 * bend - pitch
        lateral = -roll + side * .012
        upper = trunk * Rotation.from_euler("YX", np.column_stack((hip, lateral)))
        yaw, flexion, ankle_roll = (upper.inv() * level).as_euler("ZYX").T
        goal = np.column_stack((hip, lateral, yaw, bend, flexion - bend, ankle_roll))
        q[:, ids] += mix * (goal - q[:, ids])
    return q, mask


def project_standing(scene, poses, velocity, stance, ramp=15):
    """只在校正段附近重做落地和避碰，检查拼接点的关节速度。"""
    from scipy.ndimage import maximum_filter1d
    from .mozi_self_collision import repair

    q, mask = parallel_stance(scene.model, poses, velocity, stance, ramp)
    active = maximum_filter1d(mask.astype(int), size=4 * ramp + 1).astype(bool)
    bounds = np.flatnonzero(np.diff(np.r_[False, active, False])).reshape(-1, 2)
    for lo, hi in bounds:
        q[lo:hi], _ = repair(scene, q[lo:hi], stance[lo:hi], passes=12)
    speed = np.abs(np.diff(q[:, scene.qids], axis=0)) * CONTROL_HZ
    if np.any(speed > 9. + 1e-8):
        raise ValueError("站姿与原轨迹衔接处超速")
    return q, mask
