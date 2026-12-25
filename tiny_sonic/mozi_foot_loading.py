"""用仿真地面反力识别承重，并约束落点和接触点滑移。"""

import mujoco as mj
import numpy as np

from .mozi_stride_audit import contact_motion


LOAD_FRACTION = .12
LOAD_TICKS = 2
LANDING_RADIUS = 10


def sole_headings(data, sites):
    forward = data.site_xmat[sites].reshape(-1, 3, 3)[:, :, 0]
    return np.arctan2(forward[:, 1], forward[:, 0])


def yaw_delta(a, b):
    delta = a - b
    return np.arctan2(np.sin(delta), np.cos(delta))


def landing_targets(site_xy, headings, stance):
    """用计划承重初段的中位落点和鞋尖方向，修平接触边缘的抖动。"""
    targets = {}
    for tick, side in np.argwhere(stance[1:] & ~stance[:-1]) + [1, 0]:
        end = tick + 1
        while end < min(tick + 5, len(stance)) and stance[end, side]:
            end += 1
        xy = site_xy[tick, side]
        shift = np.median(site_xy[tick:end, side], axis=0) - xy
        shift *= min(1., .025 / max(float(np.linalg.norm(shift)), 1e-9))
        heading = headings[tick, side]
        dyaw = np.median(yaw_delta(headings[tick:end, side], heading))
        targets[int(tick), int(side)] = (xy + shift, heading + np.clip(dyaw, -.20, .20))
    return targets


def reference_feet(scene, clip):
    data = mj.MjData(scene.model)
    poses = clip.qpos if clip.control_pose is None else clip.control_pose
    positions = np.empty((len(poses), 2, 2))
    headings = np.empty((len(poses), 2))
    for i, pose in enumerate(poses):
        data.qpos[:] = pose
        mj.mj_kinematics(scene.model, data)
        positions[i] = data.site_xpos[scene.sites, :2]
        headings[i] = sole_headings(data, scene.sites)
    return positions, headings


class FootLoadingReward:
    def __init__(self, scene, clips, mode):
        self.mode = mode
        self.threshold = LOAD_FRACTION * float(scene.model.body_mass.sum()) * abs(scene.model.opt.gravity[2])
        self.targets = {}
        if mode == "landing":
            for clip in clips:
                xy, yaw = reference_feet(scene, clip)
                self.targets[clip.name] = landing_targets(xy, yaw, clip.stance)
        self.reward_frames = 0
        self.events = 0

    def step(self, body, streak):
        scene, data, clip, tick = body.scene, body.data, body.clip, body.tick
        motion = contact_motion(scene.model, data, scene.feet, scene.floor, scene.sites)
        streak[:] = np.where(motion[:, 0] >= self.threshold, streak + 1, 0)
        loaded = streak >= LOAD_TICKS
        score = 0.
        if self.mode == "support":
            planned = clip.stance[tick] & clip.stance[max(0, tick - 3)]
            if planned.any():
                self.reward_frames += 1
                score = -.65 * np.minimum(motion[:, 3] / .15, 1.5)[planned & loaded].sum()
                score -= .25 * np.count_nonzero(planned & ~loaded)
                score /= int(planned.sum())
            return float(score)

        targets = self.targets[clip.name]
        for side in np.flatnonzero(streak == LOAD_TICKS):
            first = tick - LOAD_TICKS + 1
            for dt in sorted(range(-LANDING_RADIUS, LANDING_RADIUS + 1), key=abs):
                if (first + dt, side) in targets:
                    target_xy, target_yaw = targets[first + dt, side]
                    xy = data.site_xpos[scene.sites[side], :2]
                    yaw = sole_headings(data, scene.sites)[side]
                    error = np.linalg.norm(xy - target_xy)
                    score -= 1.6 * min(error / .08, 2.) + .6 * min(abs(yaw_delta(yaw, target_yaw)) / .6, 2.)
                    self.events += 1
                    break
        self.reward_frames += int(score != 0.)
        return float(score)
