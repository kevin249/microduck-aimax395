"""用仿真接触力、质心速度和膝部偏差训练换脚，不增加部署输入。"""
import mujoco as mj
import numpy as np

from .mozi_mocap_train import LocalEpisode
from .mozi_start_study import _normal_load


def load_targets(stance, preview=5):
    """双脚支撑末期逐渐把承重移到下一只支撑脚，单脚期不要求提前落脚。"""
    stance = np.asarray(stance, dtype=bool)
    if (stance.ndim != 2 or stance.shape[1] != 2 or not len(stance)
            or not stance.any(axis=1).all() or preview < 1):
        raise ValueError("需要连续支撑标注及正的预览步数")
    count = stance.sum(axis=1)
    target = stance / count[:, None]
    double = count == 2
    # 反向覆盖确保只选最近的单脚期，即使其长度短于预览窗。
    for gap in range(min(preview, len(stance) - 1), 0, -1):
        idx = np.flatnonzero(double[:-gap] & ~double[gap:])
        mix = (preview + 1 - gap) / (preview + 1)
        target[idx] = .5 + mix * (stance[idx + gap] - .5)
    return target


def transfer_terms(load, desired, knee_error, capture_dist):
    """承重以体重为单位。欠载、错脚和冲击均有代价，空中不获得膝部奖励。"""
    total = float(load.sum())
    share = load / max(total, .05)
    supported = min(1., total / .8)
    weight = supported * np.exp(-2.5 * np.sum((share - desired) ** 2))
    balance = np.exp(-180. * max(0., capture_dist - .025) ** 2)
    knees = np.minimum(load, desired) @ np.exp(-.5 * (knee_error / .15) ** 2)
    return float(.65 * weight + .60 * balance + .35 * knees - .12 * min(max(total - 1.6, 0.), 2.))


class TransferEpisode(LocalEpisode):
    def __init__(self, scene, **kwargs):
        super().__init__(scene, **kwargs)
        self.gravity = abs(scene.model.opt.gravity[2])
        self.weight = scene.model.body_mass.sum() * self.gravity
        self.knees = [scene.model.joint(side + "_knee").qposadr.item() for side in ("right", "left")]

    def step(self, action, assistance=0., training=False):
        reward, failure, stats = super().step(action, assistance, training)
        if not training or failure or stats is None:
            return reward, failure, stats
        scene, data, clip, t = self.scene, self.data, self.clip, self.tick
        load = _normal_load(scene, self) / self.weight
        mj.mj_subtreeVel(scene.model, data)
        com = data.subtree_com[scene.trunk]
        velocity = data.subtree_linvel[scene.trunk, :2]
        capture = com[:2] + velocity * np.sqrt(max(.09, com[2]) / self.gravity)
        feet = data.site_xpos[scene.sites, :2]
        desired = clip.transfer_targets[t]
        center = desired @ feet
        distance = np.linalg.norm(capture - center)
        reference = clip.qpos if clip.control_pose is None else clip.control_pose
        error = data.qpos[self.knees] - reference[t, self.knees]
        return reward + transfer_terms(load, desired, error, distance), failure, stats
