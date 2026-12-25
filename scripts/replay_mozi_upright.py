"""用 MOZI 的 BAM 平地模型运行直立转身候选。只向仿真器发送指令。"""
import argparse
from pathlib import Path

import mujoco as mj
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from tiny_sonic.mozi_contact_reset import sole_jacobian
from tiny_sonic.mozi_gravity import checkpoint_load_model, configured, dynamic_gain, settings
from tiny_sonic.mozi_mocap_reference import CONTROL_HZ
from tiny_sonic.mozi_mocap_train import (
    Clip, LIMIT, LOCAL_OBS, LocalEpisode, ROUTE_ERROR_DIM, ROUTE_ERROR_LAYOUT, Scene,
    agent_factory, build_local_commands,
)
from tiny_sonic.mozi_virtual_contact import ContactModel, LoadModel, checkpoint_contact_mode
from tiny_sonic.upstream import pinned


def turn_clip(scene, name, poses):
    """从几何参考重建速度和支撑计划。轨迹文件不包含实际仿真状态或控制输出。"""
    m = scene.model
    if (poses.ndim != 2 or poses.shape[1] != m.nq or len(poses) < CONTROL_HZ
            or not np.isfinite(poses).all() or not np.allclose(np.linalg.norm(poses[:, 3:7], axis=1), 1.)):
        raise ValueError("直立参考的维度、数值或根姿态异常")
    d = mj.MjData(m)
    v = np.empty((len(poses), m.nv))
    stance = np.empty((len(poses), 2), bool)
    for i, q in enumerate(poses):
        mj.mj_differentiatePos(m, v[i], 2./CONTROL_HZ, poses[max(0, i-1)], poses[min(i+1, len(poses)-1)])
        d.qpos[:] = q
        stance[i] = sole_jacobian(scene, d)[0] < .0003
    if not stance.any(axis=1).all():
        raise ValueError("转身参考存在双脚同时离地")
    up = Rotation.from_quat(np.roll(poses[:, 3:7], -1, axis=1)).as_matrix()[:, 2]
    clip = Clip(name, poses, v, up, np.zeros(len(poses), bool), stance, ())
    clip.local_command = build_local_commands(scene, clip)
    clip.control_pose = poses
    clip.control_command = clip.local_command.copy()
    clip.reset_from_targets = True
    return clip


@torch.inference_mode()
def replay(scene, bundle, name):
    weights = {"fast": "upright.pt", "natural": "natural.pt", "natural-link": "natural.pt"}
    checkpoint = weights.get(name.rsplit("-", 1)[0], "tall.pt")
    ck = torch.load(bundle / checkpoint, weights_only=True, map_location="cpu")
    if ck["layout"] != ROUTE_ERROR_LAYOUT:
        raise ValueError("需要带路线误差观测的原宽度 Tiny SONIC")
    with np.load(bundle / "turn-refs.npz", allow_pickle=False) as data:
        clip = turn_clip(scene, name, data[name])
    net = agent_factory(ck["layout"], LOCAL_OBS + ROUTE_ERROR_DIM)()
    net.load_state_dict(ck["agent"])
    net.eval()
    body = LocalEpisode(scene)
    body.contact_model = ContactModel.load(bundle / "contact-model.npz")
    body.contact_observation = checkpoint_contact_mode(ck, body.contact_model, "bam")
    body.observe_route_error = True
    load = checkpoint_load_model(ck, LoadModel.load(bundle / "load-model.npz"))
    obs = body.reset(configured(clip, settings(ck), load, dynamic_gain(ck)), 0)
    path = [body.data.qpos.copy()]
    for _ in range(len(clip.qpos)-1):
        command = LIMIT * net.actor(torch.from_numpy(obs)).tanh().numpy()
        _, failure, stats = body.step(command)
        if failure or stats is None:
            raise RuntimeError(f"{name} 在 {body.tick/CONTROL_HZ:.2f} 秒未通过仿真检查，原因 {failure}")
        path.append(body.data.qpos.copy())
        obs = body.observation()
    return np.asarray(path)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("bundle", type=Path)
    cli.add_argument("--upstream", type=Path)
    cli.add_argument("--mode", choices=("brisk", "fast", "link", "natural", "natural-link"), default="brisk")
    cli.add_argument("--side", choices=("L", "R"), default="R")
    cli.add_argument("--trace", type=Path)
    args = cli.parse_args()
    torch.set_num_threads(1)
    scene = Scene(pinned("mozi_rl", args.upstream), actuator="bam", contact_reset=True, leg_command_speed=11.)
    name = f"{args.mode}-{args.side}"
    q = replay(scene, args.bundle, name)
    yaw = Rotation.from_quat(q[:, [4, 5, 6, 3]]).as_euler("ZYX", degrees=True)[:, 0]
    print(f"{name} 完成，机身净偏航 {yaw[-1]-yaw[0]:.2f}°，左转为正")
    if args.trace:
        np.savez_compressed(args.trace, poses=q)


if __name__ == "__main__":
    main()
