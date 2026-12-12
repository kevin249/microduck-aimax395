"""离线联合求解机身和支撑脚的水平轨迹，保留独立的原始评分参考。"""
import mujoco as mj
import numpy as np
from scipy.linalg import solveh_banded
from scipy.ndimage import distance_transform_edt
from scipy.sparse import diags, eye, kron

from .mozi_mocap_reference import CONTROL_HZ
from .mozi_stance_heading import leg_axes, still_frames


def continuous_path(xy, feet, stance, *, smooth, grip):
    """同时抑制机身二阶差分和连续支撑时脚心的平移。输入单位为米。"""
    xy = np.asarray(xy, dtype=float)
    feet = np.asarray(feet, dtype=float)
    st = np.asarray(stance)
    if (xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < 3 or feet.shape != (len(xy), 2, 2)
            or st.shape != (len(xy), 2) or not np.isin(st, [0, 1]).all() or not st.any(axis=1).all()
            or not np.isfinite(xy).all() or not np.isfinite(feet).all()
            or not np.isfinite([smooth, grip]).all() or min(smooth, grip) < 0.):
        raise ValueError("连续求解需要有效的机身、双脚位置和非负约束权重")
    n = len(xy)
    d1 = diags([-1., 1.], [0, 1], shape=(n - 1, n))
    d2 = diags([1., -2., 1.], [0, 1, 2], shape=(n - 2, n))
    # 每帧按机身、右脚、左脚排列，脚的变量为相对机身的修正量。
    h = kron(eye(n), diags([1., 2., 2.]))
    h = h + kron(d2.T @ d2, diags([smooth, 12., 12.]))
    rhs = np.zeros((n, 3, 2))
    rhs[:, 0] = -smooth * (d2.T @ (d2 @ xy))
    for i in range(2):
        mask = np.logical_and(st[:-1, i], st[1:, i])
        diff = d1.T @ diags(float(grip) * mask) @ d1
        v = np.zeros(3)
        v[[0, 1 + i]] = 1.
        h = h + kron(diff, np.outer(v, v))
        rhs[:, [0, 1 + i]] -= (diff @ feet[:, i])[:, None]
    # 固定首末位置。消去两个边界变量后保持对称带状结构。
    free = np.ones(3 * n)
    free[[0, -3]] = 0.
    mask = diags(free)
    h = (mask @ h @ mask + diags(1. - free)).tocsr()
    band = np.zeros((7, 3 * n))
    for k in range(7):
        band[k, :3 * n - k] = h.diagonal(-k)
    offsets = solveh_banded(band, rhs.reshape(-1, 2) * free[:, None], lower=True)
    offsets = offsets.reshape(n, 3, 2)
    return xy + offsets[:, 0], offsets[:, 1:]


def _geometry(scene, q, ids):
    model = scene.model
    data = mj.MjData(model)
    dofs = model.jnt_dofadr[np.searchsorted(model.jnt_qposadr, ids)]
    feet = np.empty((len(q), 2, 3))
    frames = np.empty((len(q), 2, 3, 3))
    jac = np.empty((len(q), 2, 6, 6))
    jp, jr = np.empty((2, 3, model.nv))
    for t, pose in enumerate(q):
        data.qpos[:] = pose
        mj.mj_kinematics(model, data)
        mj.mj_comPos(model, data)
        feet[t] = data.site_xpos[scene.sites]
        frames[t] = data.site_xmat[scene.sites].reshape(2, 3, 3)
        for side, site in enumerate(scene.sites):
            mj.mj_jacSite(model, data, jp, jr, site)
            jac[t, side, :3] = jp[:, dofs[side]]
            jac[t, side, 3:] = .06 * jr[:, dofs[side]]
    return feet, frames, jac


def continuous_targets(scene, poses, velocity, stance, *, smooth, grip):
    """水平路径仅用于预览速度，逆解双腿后仍沿用原始路线和机身朝向。"""
    q = np.array(poses, dtype=float, copy=True)
    st = np.asarray(stance)
    if q.ndim != 2 or q.shape != (len(st), scene.model.nq) or not np.isfinite(q).all():
        raise ValueError("关节轨迹无效")
    quiet = still_frames(velocity, st)
    ids = leg_axes(scene.model)
    feet, frames, jac = _geometry(scene, q, ids)
    path, delta = continuous_path(q[:, :2], feet[:, :, :2], st, smooth=smooth, grip=grip)
    if quiet.any():
        u = np.minimum(1., distance_transform_edt(~quiet) / 10.)
        delta *= (u * u * (3. - 2. * u))[:, None, None]
    delta *= np.minimum(1., .028 / np.maximum(1.e-9, np.linalg.norm(delta, axis=2)))[:, :, None]
    goal = feet.copy()
    goal[:, :, :2] += delta
    initial = q[:, ids].copy()
    current, orientation = feet, frames
    for it in range(2):
        if it:
            current, orientation, jac = _geometry(scene, q, ids)
        rot = .5 * np.cross(orientation, frames, axis=-2).sum(axis=-1)
        err = np.concatenate([goal - current, .06 * rot], axis=-1)
        jt = jac.transpose(0, 1, 3, 2)
        change = np.linalg.solve(jt @ jac + .018**2 * np.eye(6), jt @ err[..., None])[..., 0]
        q[:, ids] = initial + np.clip(q[:, ids] - initial + change, -.23, .23)
    return q, path


def preview_velocity(path):
    path = np.asarray(path, dtype=float)
    if path.ndim != 2 or path.shape[1] != 2 or len(path) < 3 or not np.isfinite(path).all():
        raise ValueError("机身预览路径无效")
    return np.gradient(path, 1. / CONTROL_HZ, axis=0)


def project_file(scene, source, previous, dest, *, smooth, grip):
    """生成可供训练、复验共用的单条轨迹。源文件和之前的控制目标均保持不变。"""
    from .mozi_self_collision import repair
    from .mozi_sole_targets import digest
    from hashlib import sha256
    if dest.exists():
        raise FileExistsError(dest)
    src_hash = digest(source)
    with np.load(source, allow_pickle=False) as ref, np.load(previous, allow_pickle=False) as old:
        if old["source"].item() != src_hash:
            raise ValueError("原始参考哈希不匹配")
        st, vel, ref_q = ref["stance"].astype(bool), ref["qvel"], ref["qpos"]
        current = old["targets"]
    pre, path = continuous_targets(scene, current, vel, st, smooth=smooth, grip=grip)
    q, stats = repair(scene, pre, st, speed=9., passes=12)
    frozen = [0, 1, 3, 4, 5, 6]
    if not np.array_equal(q[:, frozen], ref_q[:, frozen]):
        raise ValueError("机身路线或朝向改变")
    tmp = dest.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, targets=q, source=src_hash, preview_xy=path)
    tmp.replace(dest)
    return dict(frames=len(q), source=src_hash, smooth=smooth, grip=grip, stats=stats,
                sha=sha256(q.tobytes()).hexdigest(), preview=sha256(path.tobytes()).hexdigest())


if __name__ == "__main__":
    import argparse
    from pathlib import Path
    from .mozi_mocap_train import Scene
    from .upstream import pinned
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "previous", "dest"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--smooth", required=True, type=float)
    parser.add_argument("--grip", required=True, type=float)
    args = parser.parse_args()
    scene = Scene(pinned("mozi_rl", args.upstream), actuator="bam", contact_reset=True, leg_command_speed=11.)
    print(project_file(scene, args.source, args.previous, args.dest, smooth=args.smooth, grip=args.grip))
