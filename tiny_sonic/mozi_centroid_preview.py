"""从足底接触和质心加速度核查行走参考，构造控制器用的水平速度预览。"""
import numpy as np
from scipy.linalg import solveh_banded
from scipy.sparse import diags

from .mozi_mocap_reference import CONTROL_HZ


PRESETS = {"light": (12., 4.), "center": (120., 12.), "firm": (480., 65.), "smooth": (1200., 0.)}


def add_centroid_argument(parser):
    parser.add_argument("--centroid-preview", choices=tuple(PRESETS),
                        help="仅替换控制端的局部水平速度预览，使用 BAM 足底网格")


def apply_preview(clips, model, preset):
    """在构造步态反馈之前替换速度参考，保留验收及初始化所用数据。"""
    smooth, grip = PRESETS[preset]
    for clip in clips:
        clip.control_command = preview_command(clip, model, smooth=smooth, grip=grip)


def dynamics_samples(com, slip, stance, *, friction=.8, gravity=9.81):
    """离散质心运动所需的地面合力除以质量，滑移取当前脚底材料点的水平速度。"""
    com = np.asarray(com, float)
    slip = np.asarray(slip, float)
    st = np.asarray(stance)
    if (com.ndim != 2 or com.shape[1] != 3 or len(com) < 3 or st.shape != (len(com), 2)
            or slip.shape != (len(com), 2, 2) or not np.isfinite(com).all()
            or not np.isfinite(slip).all() or not np.isin(st, [0, 1]).all() or not st.any(axis=1).all()
            or not np.isfinite([friction, gravity]).all() or min(friction, gravity) <= 0.):
        raise ValueError("需要有效的质心轨迹、支撑标注、摩擦系数及足底速度")
    st = st.astype(bool)
    force = np.diff(com, 2, axis=0) * CONTROL_HZ**2
    normal = gravity + force[:, 2]
    planar = np.linalg.norm(force[:, :2], axis=1)
    transfer = np.any(st[:-1] != st[1:], axis=1)
    loaded = st[1:-1] & st[:-2] & st[2:]
    return dict(normal=normal, planar=planar, change=transfer[:-1] | transfer[1:],
                tensile=normal < 0., excess=planar > friction * np.maximum(normal, 0.),
                sliding=np.linalg.norm(slip[1:-1], axis=2), loaded=loaded)


def contact_geometry(model, poses, trunk, soles):
    """只做运动学。每帧以当前最低点在相邻帧的位置差估算滑移，避开切换顶点的假跳变。"""
    import mujoco as mj
    from scipy.spatial import ConvexHull
    poses = np.asarray(poses)
    if (poses.ndim != 2 or poses.shape[1] != model.nq or len(poses) < 3
            or not np.isfinite(poses).all() or len(soles) != 2):
        raise ValueError("需要有限姿态及双脚碰撞几何")
    data = mj.MjData(model)
    com = np.empty((len(poses), 3))
    pos = np.empty((len(poses), 2, 3))
    rot = np.empty((len(poses), 2, 3, 3))
    for i, pose in enumerate(poses):
        data.qpos[:] = pose
        mj.mj_kinematics(model, data)
        mj.mj_comPos(model, data)
        com[i] = data.subtree_com[trunk]
        pos[i] = data.geom_xpos[list(soles)]
        rot[i] = data.geom_xmat[list(soles)].reshape(2, 3, 3)
    slip = np.gradient(pos[:, :, :2], 1. / CONTROL_HZ, axis=0)
    for side, g in enumerate(soles):
        mesh = model.geom_dataid[g]
        if mesh < 0:
            raise ValueError("需要足底碰撞网格")
        start = model.mesh_vertadr[mesh]
        verts = model.mesh_vert[start:start + model.mesh_vertnum[mesh]].astype(float)
        hull = verts[ConvexHull(verts).vertices]
        contact = hull[(rot[:, side, 2] @ hull.T).argmin(axis=1)]
        delta = np.gradient(rot[:, side, :2], 1. / CONTROL_HZ, axis=0)
        slip[:, side] += np.einsum("tij,tj->ti", delta, contact)
    return com, slip


def centroid_preview(com, slip, stance, *, smooth=120., grip=12.):
    """同时减小质心水平加速度和连续承重脚滑移，返回逐帧水平位置修正，首尾固定。"""
    samples = dynamics_samples(com, slip, stance)
    if not np.isfinite([smooth, grip]).all() or min(smooth, grip) < 0.:
        raise ValueError("平滑和接触权重必须非负且有限")
    n = len(com)
    d2 = diags([1., -2., 1.], [0, 1, 2], shape=(n - 2, n))
    dc = diags([-.5, .5], [0, 2], shape=(n - 2, n))
    mask = samples["loaded"]
    weights = diags(mask.sum(axis=1, dtype=float))
    h = diags(np.ones(n)) + smooth * (d2.T @ d2) + grip * (dc.T @ weights @ dc)
    rhs = -smooth * (d2.T @ np.diff(np.asarray(com, float)[:, :2], 2, axis=0))
    rhs -= grip * (dc.T @ (np.asarray(slip)[1:-1] * mask[:, :, None]).sum(axis=1)) / CONTROL_HZ
    h = h.tocsr()[1:-1, 1:-1]
    band = np.zeros((min(3, n - 2), n - 2))
    for k in range(len(band)):
        band[k, :n - 2 - k] = h.diagonal(-k)
    result = np.zeros((n, 2))
    result[1:-1] = solveh_banded(band, rhs[1:-1], lower=True)
    return result


def preview_command(clip, model, *, smooth, grip, geometry=None):
    """仅改变控制侧局部水平速度。重置速度、原姿态、验收目标均不变。"""
    from scipy.spatial.transform import Rotation
    if clip.control_pose is None or clip.control_command is None:
        raise ValueError("需要已完成足底校正的轨迹和控制目标")
    if not np.array_equal(clip.control_command[:, 19:21], clip.local_command[:, 19:21]):
        raise ValueError("不可叠加其他速度预览")
    if geometry is None:
        feet = [model.geom(s + "_sole_collision").id for s in ("right", "left")]
        geometry = contact_geometry(model, clip.control_pose, model.body("trunk").id, feet)
    dx = centroid_preview(*geometry, clip.stance, smooth=smooth, grip=grip)
    dv = np.gradient(dx, 1. / CONTROL_HZ, axis=0)
    heading = Rotation.from_quat(clip.control_pose[:, [4, 5, 6, 3]]).as_matrix()[:, :2, 0]
    heading /= np.maximum(np.linalg.norm(heading, axis=1, keepdims=True), 1.e-8)
    result = clip.control_command.copy()
    result[:, 19] += np.sum(heading * dv, axis=1)
    result[:, 20] += heading[:, 0] * dv[:, 1] - heading[:, 1] * dv[:, 0]
    return result
