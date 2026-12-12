"""只在训练时使用的摆腿离地和落脚间距奖励，不改变动作、观测或判摔条件。"""
import numpy as np
from scipy.ndimage import distance_transform_edt
from scipy.spatial.transform import Rotation

from .mozi import JOINT_COUNT
from .mozi_mocap_reference import CONTROL_HZ
from .mozi_transfer_reward import TransferEpisode
from .mozi_stance_heading import foot_inward, still_frames


def swing_weights(stance):
    """为每只脚计算摆动中段权重、落脚附近权重。静止双支撑返回零。"""
    feet = np.asarray(stance, dtype=bool)
    if feet.ndim != 2 or feet.shape[1] != 2 or not len(feet) or not feet.any(axis=1).all():
        raise ValueError("平地训练每帧至少需要一只支撑脚")
    weights = np.zeros((len(feet), 2, 2))
    radius = round(.12 * CONTROL_HZ)
    for side, support in enumerate(feet.T):
        distance = distance_transform_edt(np.r_[False, ~support, False])[1:-1]
        u = np.minimum(distance / radius, 1.)
        weights[:, side, 0] = u * u * (3. - 2. * u)
        for contact in np.flatnonzero(support[1:] & ~support[:-1]) + 1:
            sl = slice(max(0, contact - radius), min(len(feet), contact + radius + 1))
            w = 1. - np.abs(np.arange(sl.start, sl.stop) - contact) / (radius + 1.)
            weights[sl, side, 1] = np.maximum(weights[sl, side, 1], w)
    return weights


def clearance_term(height, touching, supported):
    """要求另一脚仍在地上。脚底离地 12 毫米后不再鼓励抬高。"""
    if not supported:
        return -.5
    if touching:
        return -.45
    return .70 * min(1., max(0., height / .012))


def spacing_term(actual, expected):
    """用原始参考的有符号双脚前后间距约束方向，允许轻微误差。"""
    return .75 * np.exp(-.5 * ((actual - expected) / .038)**2) - .35


def prepare_posture(clip):
    """按贴地控制轨迹取机身高度和竖直方向，静止时段仍由原始运动标注决定。"""
    q = clip.control_pose
    if q is None:
        raise ValueError("机身姿态奖励需要贴地控制轨迹")
    clip.control_up = Rotation.from_quat(q[:, [4, 5, 6, 3]]).as_matrix()[:, 2, :].copy()
    clip.still = still_frames(clip.qvel, clip.stance)


def posture_term(height_error, supported, tilt_error=None):
    """只奖励支撑脚接地时贴近目标的高度和倾角，不限制航向。"""
    if not supported:
        return -.5
    value = .85 * np.exp(-.5 * (height_error / .009)**2) - .45
    if tilt_error is not None:
        value += 1.2 * np.exp(-.5 * (tilt_error @ tilt_error) / .12**2) - .6
    return value


def inward_cost(angles):
    """左右脚分别检查，在静站时抑制任意一脚超过三度的内扣。"""
    return .65 * min(1., max(0., (max(angles) - 3.) / 4.))


class SwingEpisode(TransferEpisode):
    def __init__(self, scene, *, stride=False, posture=None, **kwargs):
        super().__init__(scene, **kwargs)
        if posture not in (None, "height", "support"):
            raise ValueError("未知机身姿态奖励")
        self.stride = stride or posture is not None
        self.posture = posture
        self.vertices = []
        m = scene.model
        for geom in scene.feet:
            mesh = m.geom_dataid[geom]
            if mesh < 0:
                raise ValueError("需使用足底碰撞网格计算最低点")
            first = m.mesh_vertadr[mesh]
            self.vertices.append(m.mesh_vert[first:first + m.mesh_vertnum[mesh]].astype(float))

    def step(self, action, assistance=0., training=False):
        reward, failure, stats = super().step(action, assistance, training)
        if not training or failure or stats is None:
            return reward, failure, stats
        t, scene, data = self.tick, self.scene, self.data
        weights = self.clip.swing_weights[t]
        for side in (0, 1):
            if weights[side, 0] > 0:
                geom = scene.feet[side]
                low = data.geom_xpos[geom, 2] + (self.vertices[side] @ data.geom_xmat[geom, 6:9]).min()
                reward += weights[side, 0] * clearance_term(
                    low, self.feet_on_floor[side], self.feet_on_floor[1 - side])
                if self.posture:
                    tilt = (data.xmat[scene.trunk, 6:9] - self.clip.control_up[t]
                            if self.posture == "support" else None)
                    reward += weights[side, 0] * posture_term(
                        data.qpos[2] - self.clip.control_pose[t, 2], self.feet_on_floor[1 - side], tilt)
        if self.posture and self.clip.still[t]:
            reward -= inward_cost(foot_inward(data, scene.trunk, scene.sites))
        landing = max(weights[0, 1], weights[1, 1])
        if self.stride and landing > 0.:
            fwd = data.xmat[scene.trunk].reshape(3, 3)[:, 0]
            actual = (data.site_xpos[scene.sites[0]] - data.site_xpos[scene.sites[1]]) @ fwd
            reference = self.clip.local_command[t]
            expected = reference[JOINT_COUNT + 6] - reference[JOINT_COUNT + 9]
            reward += landing * spacing_term(actual, expected)
        return float(reward), failure, stats
