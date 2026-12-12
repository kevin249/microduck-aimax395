"""逐拍保存支撑脚受力、落点和关节跟随数据，供仿真失稳诊断。"""
from collections import deque

import mujoco as mj
import numpy as np

from .mozi import JOINT_COUNT
from .mozi_mocap_reference import CONTROL_HZ
from .mozi_mocap_train import _planar_velocity


class SupportTrace:
    def __init__(self, scene, reference, start, max_steps=None, poses=False, summarize_rates=False):
        self.reference, self.start = reference, start
        self.reference_data = mj.MjData(scene.model)
        self.weight = scene.model.body_mass.sum() * abs(scene.model.opt.gravity[2])
        self.torque_limit = np.max(np.abs(scene.model.actuator_forcerange), axis=1)
        self.rows = deque(maxlen=max_steps)
        self.poses = poses
        self.rate_buckets = [] if summarize_rates else None
        if poses:
            self.support_geoms = np.zeros(scene.model.ngeom, dtype=bool)
            self.support_geoms[list(scene.support_geoms)] = True
            self.foot_geoms = set(scene.feet)

    def __call__(self, body, loads):
        scene, data = body.scene, body.data
        model, tick = scene.model, body.tick
        ref = self.reference_data
        ref.qpos[:] = self.reference.qpos[tick]
        mj.mj_kinematics(model, ref)
        mj.mj_subtreeVel(model, data)
        feet = data.site_xpos[scene.sites]
        reference_feet = ref.site_xpos[scene.sites]
        heading = ref.xmat[scene.trunk].reshape(3, 3)[:2, 0]
        heading = heading / max(float(np.linalg.norm(heading)), 1e-8)
        lateral = np.array([-heading[1], heading[0]])
        com = data.subtree_com[scene.trunk]
        vcom = data.subtree_linvel[scene.trunk]
        capture = com[:2] + vcom[:2] * np.sqrt(max(com[2], .04) / abs(model.opt.gravity[2]))
        ratio = np.abs(data.actuator_force) / self.torque_limit
        command_error = np.abs(data.ctrl - data.qpos[scene.qids])
        row = dict(
            tick=tick - self.start,
            expected=self.reference.stance[tick].tolist(),
            load_bodyweight=(loads / self.weight).tolist(),
            foot_xy=feet[:, :2].tolist(),
            lateral_placement_m=((feet[:, :2] - reference_feet[:, :2]) @ lateral).tolist(),
            frontal_placement_m=((feet[:, :2] - reference_feet[:, :2]) @ heading).tolist(),
            capture_rel_foot_m=((capture - feet[:, :2]) @ lateral).tolist(),
            com_lateral_velocity_m_s=float(vcom[:2] @ lateral),
            root_velocity_m_s=data.qvel[:3].tolist(),
            root_angular_velocity_rad_s=data.qvel[3:6].tolist(),
            trunk_tilt_degrees=float(np.degrees(np.arccos(np.clip(data.xmat[scene.trunk, 8], -1., 1.)))),
            capped_joints=np.flatnonzero(ratio >= .995).tolist(),
            joint_target_mae_rad=float(command_error.mean()),
        )
        if self.poses:
            row.update(qpos=data.qpos.tolist(), reference_qpos=ref.qpos.tolist())
            contacts = data.contact.geom[:data.ncon]
            surface = self.support_geoms[contacts]
            other = contacts[(~surface) & surface.any(axis=1, keepdims=True)]
            row["nonfoot_support_contacts"] = sorted(
                model.geom(int(geom)).name for geom in set(other) - self.foot_geoms)
            if self.reference.ground_contacts is not None:
                row["planned_body_support"] = [
                    name for name, active in zip(self.reference.ground_contact_names,
                                                 self.reference.ground_contacts[tick], strict=True) if active]
        if self.reference.local_command is not None:
            # Keep the signed components used by the score, including the
            # original reference when the controller previews a modified target.
            frame = data.xmat[scene.trunk].reshape(3, 3)
            local_rate = np.r_[_planar_velocity(frame, data.qvel[:3]), frame[2] @ data.qvel[3:6]]
            reference_rate = self.reference.local_command[tick, JOINT_COUNT:JOINT_COUNT + 3]
            row["local_rate_error"] = (local_rate - reference_rate).tolist()
            if self.rate_buckets is not None and tick > self.start:
                self._add_rate_sample(row, tick)
        self.rows.append(row)

    def _add_rate_sample(self, row, tick):
        # The score excludes the initial state. Bucket the same samples with
        # the source clock so the limiting intervals can be found in the BVH.
        first = (tick - 1) // CONTROL_HZ * CONTROL_HZ
        if not self.rate_buckets or self.rate_buckets[-1]["source_second"] != first // CONTROL_HZ:
            self.rate_buckets.append(dict(source_second=first // CONTROL_HZ, first_tick=tick, stop_tick=tick, steps=0,
                                          speed_error_sum=0., yaw_error_sum=0.,
                                          unserved_stance=0, expected_stance=0,
                                          max_trunk_tilt_deg=0.))
        bucket = self.rate_buckets[-1]
        x, y, yaw = row["local_rate_error"]
        bucket["stop_tick"] = tick
        bucket["steps"] += 1
        bucket["speed_error_sum"] += float(np.hypot(x, y))
        bucket["yaw_error_sum"] += abs(yaw)
        bucket["expected_stance"] += sum(row["expected"])
        bucket["unserved_stance"] += sum(
            expected and load < .05
            for expected, load in zip(row["expected"], row["load_bodyweight"], strict=True)
        )
        bucket["max_trunk_tilt_deg"] = max(bucket["max_trunk_tilt_deg"], row["trunk_tilt_degrees"])
