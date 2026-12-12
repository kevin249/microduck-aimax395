"""平地动作起点校正。只在重置时调整根高度和腿关节，保留原始参考供打分。"""
import mujoco as mj
import numpy as np

from .mozi_flex import LEG_JOINTS


def sole_jacobian(scene, data):
    """求鞋底最低网格点及其相对各自由度的竖直速度雅可比。"""
    model = scene.model
    mj.mj_kinematics(model, data)
    mj.mj_comPos(model, data)
    height = np.empty(2)
    jac = np.empty((2, model.nv))
    linear = np.empty((3, model.nv))
    for i, geom in enumerate(scene.feet):
        mesh = model.geom_dataid[geom]
        if mesh < 0:
            raise ValueError("需要 MOZI 足底碰撞网格")
        start = model.mesh_vertadr[mesh]
        vertices = model.mesh_vert[start:start + model.mesh_vertnum[mesh]]
        mat = data.geom_xmat[geom].reshape(3, 3)
        point = mat @ vertices[(vertices @ mat[2]).argmin()] + data.geom_xpos[geom]
        mj.mj_jac(model, data, linear, None, point, model.geom_bodyid[geom])
        height[i], jac[i] = point[2], linear[2]
    return height, jac


def align_start(scene, data, support, *, velocity=True, previous=None, max_step=None, keep_pose=False):
    """保留支撑脚轻微预压，摆动脚只在间隙不足时上抬。未收敛时仍返回实测误差。"""
    model = scene.model
    support = np.asarray(support, dtype=bool)
    if (support.shape != (2,) or not support.any() or len(scene.support_geoms) != 1
            or model.geom_type[scene.floor] != mj.mjtGeom.mjGEOM_PLANE or model.geom_pos[scene.floor, 2] != 0):
        raise ValueError("仅支持至少一脚支撑的零高度平地起点")
    legs = [model.joint(f"{side}_{name}").id for side in ("right", "left") for name in LEG_JOINTS]
    qi = np.r_[2, model.jnt_qposadr[legs]]
    vi = np.r_[2, model.jnt_dofadr[legs]]
    original = data.qpos[qi].copy()
    limit = np.r_[.022, np.full(12, .32)]
    lower = np.maximum(original - limit, np.r_[-np.inf, model.jnt_range[legs, 0]])
    upper = np.minimum(original + limit, np.r_[np.inf, model.jnt_range[legs, 1]])
    if previous is not None:
        previous_legs = previous[qi[1:]]
        rate_lower = np.maximum(previous_legs - max_step, model.jnt_range[legs, 0])
        rate_upper = np.minimum(previous_legs + max_step, model.jnt_range[legs, 1])
        # 关节行程和帧间位移上限优先，动作跳变较大时允许偏离原始位姿。
        lower[1:] = np.clip(lower[1:], rate_lower, rate_upper)
        upper[1:] = np.clip(upper[1:], rate_lower, rate_upper)
        data.qpos[qi] = np.clip(original, lower, upper)
    scale = np.r_[.055, np.ones(12)]
    height, jac = sole_jacobian(scene, data)
    initial = height
    target = np.where(support, -.0003, np.maximum(.003, initial))
    if keep_pose and (previous is not None or np.any(height[support] >= 0.)
                      or np.any(height[support] < -.001) or np.any(height[~support] < 0.)):
        raise ValueError("从控制目标起步需要已验证的足底高度和支撑标注")
    for _ in range(0 if keep_pose else 16):
        error = target - height
        if np.abs(error).max() < .00005:
            break
        a = jac[:, vi] * scale
        step = scale * (a.T @ np.linalg.solve(a @ a.T + np.eye(2) * 1e-6, error))
        data.qpos[qi] = np.clip(data.qpos[qi] + step, lower, upper)
        height, jac = sole_jacobian(scene, data)
    if velocity:
        a = jac[support][:, vi] * scale
        change = a.T @ np.linalg.solve(a @ a.T + np.eye(len(a)) * 1e-6, -jac[support] @ data.qvel)
        bounds = np.r_[.6, np.full(12, 12.)]
        data.qvel[vi] = np.clip(data.qvel[vi] + scale * change, -bounds, bounds)
    return dict(before_mm=(1000 * initial).tolist(), after_mm=(1000 * height).tolist(),
                matched=bool(np.array_equal(height < 0, support)), dz_mm=float(1000 * (data.qpos[2] - original[0])),
                peak_rad=float(np.max(np.abs(data.qpos[qi[1:]] - original[1:]))))
