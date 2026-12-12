"""由参考支撑脚推导预控的质心引导轨迹。"""
import mujoco as mj
import numpy as np
from scipy.linalg import solve_banded
from scipy.ndimage import gaussian_filter1d

from .mozi_mocap_reference import CONTROL_HZ


def guide_offset(scene, clip, first, stop):
    """返回平面位置和速度的引导偏移，验收参考由调用方保留。"""
    first = max(0, first - CONTROL_HZ // 2)
    end = min(len(clip.qpos), stop + CONTROL_HZ)
    stance = clip.stance[first:end]
    data = mj.MjData(scene.model)
    n = end - first
    com, foot = np.empty((n, 3)), np.empty((n, 2, 2))
    heading = np.empty((n, 2))
    for i, pose in enumerate(clip.qpos[first:end]):
        data.qpos[:] = pose
        mj.mj_kinematics(scene.model, data)
        mj.mj_comPos(scene.model, data)
        com[i] = data.subtree_com[scene.trunk]
        foot[i] = data.site_xpos[scene.sites, :2]
        heading[i] = data.xmat[scene.trunk, [0, 3]]
    heading /= np.maximum(np.linalg.norm(heading, axis=1, keepdims=True), 1e-8)
    lateral = np.stack([-heading[:, 1], heading[:, 0]], axis=1)
    g = abs(scene.model.opt.gravity[2])
    height = np.clip(np.median(com[:, 2]), .10, .24)
    smooth_com = gaussian_filter1d(com[:, :2], 4., axis=0)
    acceleration = np.gradient(np.gradient(smooth_com, axis=0), axis=0) * CONTROL_HZ**2
    desired = smooth_com - height / g * acceleration
    a = np.where(stance[:, :1], foot[:, 0], foot[:, 1])
    b = np.where(stance.all(axis=1, keepdims=True), foot[:, 1], a)
    edge = b - a
    fraction = np.clip(np.sum((desired - a) * edge, axis=1) /
                       np.maximum(np.sum(edge**2, axis=1), 1e-8), 0., 1.)
    center = a + fraction[:, None] * edge
    residual = desired - center
    forward = np.clip(np.sum(residual * heading, axis=1), -.032, .032)
    sideways = np.clip(np.sum(residual * lateral, axis=1), -.021, .021)
    zmp = center + forward[:, None] * heading + sideways[:, None] * lateral
    zmp[~stance.any(axis=1)] = desired[~stance.any(axis=1)]

    # Solve x - h/g * x'' = zmp with reference endpoints to avoid injecting
    # a discontinuity at the edges of the planning context.
    factor = height / g * CONTROL_HZ**2
    system = np.zeros((3, n))
    system[0, 2:] = system[2, :-2] = -factor
    system[1, :] = 1. + 2. * factor
    system[1, [0, -1]] = 1.
    zmp[[0, -1]] = smooth_com[[0, -1]]
    guided = solve_banded((1, 1), system, zmp)
    delta = .70 * np.clip(guided - smooth_com, -.045, .045)
    delta = gaussian_filter1d(delta, 2., axis=0)
    return first, delta, np.gradient(delta, axis=0) * CONTROL_HZ
