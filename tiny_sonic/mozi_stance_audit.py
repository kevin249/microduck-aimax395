"""按录制中所有静站区间独立复位，检查动力学回放的单脚内扣、双脚内扣和摔倒。"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .mozi_stance_heading import foot_inward, still_frames


def quiet_intervals(velocity, stance):
    mask = still_frames(velocity, stance)
    edges = np.flatnonzero(np.diff(np.r_[False, mask, False]))
    return [(int(a), int(b)) for a, b in edges.reshape(-1, 2)]


def angle_counts(angles, threshold=5.):
    """正值为内扣，按单脚分别计数，双脚同时内扣只在任一脚统计中计一次。"""
    a = np.asarray(angles, dtype=float)
    if a.ndim != 2 or a.shape[1] != 2 or not np.isfinite(a).all() or not 0 <= threshold < 180:
        raise ValueError("需要有限的左右脚朝向角和有效阈值")
    bad = a > threshold
    return dict(frames=len(a), right=int(bad[:, 0].sum()), left=int(bad[:, 1].sum()),
                both=int(bad.all(axis=1).sum()), either=int(bad.any(axis=1).sum()),
                peak_deg=float(a.max(initial=0.)))


def heading_counts(angles, threshold=5.):
    """保留单侧内扣统计，另计任一脚向内或向外偏转超限的帧数。"""
    counts = angle_counts(angles, threshold)
    a = np.asarray(angles, dtype=float)
    counts.update(peak_outward_deg=float((-a).max(initial=0.)),
                  abs_peak_deg=float(np.abs(a).max(initial=0.)),
                  outside=int((np.abs(a) > threshold).any(axis=1).sum()))
    return counts


def measure(scene, agent, clip, start, stop, *, plastic_flex="rigid", seed=42):
    import torch
    from .mozi_mocap_train import LocalEpisode, LIMIT
    from .mozi_flex import case_seed

    episode = LocalEpisode(scene, plastic_flex=plastic_flex, flex_seed=case_seed(seed, clip.name, start))
    obs = episode.reset(clip, start)
    rows = []
    fall = None
    while episode.tick < stop - 1:
        action = LIMIT * agent.actor(torch.from_numpy(obs)).tanh().numpy()
        _, failure, stats = episode.step(action)
        if stats is None:
            raise FloatingPointError((clip.name, episode.tick))
        if failure == "unexpected_fall":
            fall = episode.tick
            break
        angles = foot_inward(episode.data, scene.trunk, scene.sites)
        rows.append([episode.tick, *angles.tolist(), bool(episode.feet_on_floor.all())])
        obs = episode.observation()
    a = np.asarray(rows, dtype=float).reshape(-1, 4)
    return dict(clip=clip.name, start=start, stop=stop, expected=stop-start-1,
                initial_contact=episode.reset_metrics["contact_match"], fall=fall,
                angles=heading_counts(a[:, 1:3]), double_contact=int(a[:, 3].sum()), samples=rows,
                seed=seed, actuator=episode.drive.metrics() if episode.drive is not None else None,
                flex=episode.flex.metrics() if episode.flex is not None else None)


def main():
    import torch
    from .mozi_mocap_train import (TinySonicAgent, TINY_SONIC_LAYOUT, Scene,
                                    prepare_local_commands, load_clips)
    from .mozi_sole_targets import attach
    from .mozi_flex import MODES
    from .upstream import pinned

    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "targets", "upstream", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--actuator", choices=("bam", "bam-random"), default="bam")
    parser.add_argument("--plastic-flex", choices=MODES, default="rigid")
    parser.add_argument("--flex-seed", type=int, default=42)
    parser.add_argument("--quiet-legs", action="store_true")
    parser.add_argument("--stop-preview", action="store_true")
    parser.add_argument("--transfer-lead", type=int, choices=range(7), default=0)
    parser.add_argument("--yaw-compensation", action="store_true")
    parser.add_argument("--ankle-speed", action="store_true")
    parser.add_argument("--still-heading", action="store_true", help="在静站时按实际脚向小幅修正髋偏航")
    parser.add_argument("--stride-feedback", nargs="?", const="raw", choices=("raw", "upright", "speed", "phase"),
                        help="upright 在参考倾斜时减弱慢走反馈，speed 额外补偿高速冲击，phase 按平衡状态提前摆腿")
    parser.add_argument("--tilt-recovery", nargs="?", const="crouch", choices=("crouch", "step", "pitch"),
                        help="屈膝恢复，可选 step 保留步幅或 pitch 修正前倾")
    parser.add_argument("--swing-roll-feedback", action="store_true", help="实验性慢走侧倾纠偏，减速时渐出")
    parser.add_argument("--brake-speed", action="store_true", help="在停步前同时补偿局部前向欠速")
    parser.add_argument("--brake-balance", action="store_true", help="在减速停步时启用髋踝姿态反馈")
    from .mozi_centroid_preview import add_centroid_argument
    add_centroid_argument(parser)
    parser.add_argument("--transfer-preview-radius", type=int, default=0, help="换脚速度预览半径，单位为控制帧，默认关闭")
    parser.add_argument("--reduce-ankle-roll", action="store_true", help="前进时衰减双踝同向侧摆残差")
    parser.add_argument("--integration-steps", type=int, default=1, choices=(1, 2, 4, 8),
                        help="每次舵机更新内的物理积分次数。大于 1 仅用于步长敏感性诊断")
    args = parser.parse_args()
    if args.flex_seed < 0:
        parser.error("--flex-seed 必须为非负整数")
    if args.stride_feedback and not args.brake_balance:
        parser.error("--stride-feedback 需要 --brake-balance")
    if args.tilt_recovery and not args.brake_balance:
        parser.error("--tilt-recovery 需要 --brake-balance")
    if args.swing_roll_feedback and not args.brake_balance:
        parser.error("--swing-roll-feedback 需要 --brake-balance")
    if args.brake_speed and not args.brake_balance:
        parser.error("--brake-speed 需要 --brake-balance")
    if args.brake_balance and not args.quiet_legs:
        parser.error("--brake-balance 需要 --quiet-legs")
    if args.centroid_preview and (args.transfer_preview_radius or not args.quiet_legs or args.actuator == "position"):
        parser.error("质心预览需要 BAM 和 --quiet-legs，不能叠加换脚预览")
    if args.transfer_preview_radius < 0 or (args.transfer_preview_radius and not args.quiet_legs):
        parser.error("--transfer-preview-radius 需非负，启用时需要 --quiet-legs")
    if args.reduce_ankle_roll and not args.quiet_legs:
        parser.error("--reduce-ankle-roll 需要 --quiet-legs")
    if args.still_heading and not args.quiet_legs:
        parser.error("--still-heading 需要 --quiet-legs")
    if args.ankle_speed and not args.quiet_legs:
        parser.error("--ankle-speed 需要 --quiet-legs")
    if args.yaw_compensation and not args.quiet_legs:
        parser.error("--yaw-compensation 需要 --quiet-legs")
    if (args.transfer_lead or args.stop_preview) and not args.quiet_legs:
        parser.error("预览控制需要 --quiet-legs")
    torch.set_num_threads(1)
    manifest = json.loads((args.dataset / "manifest.json").read_text(encoding="utf-8"))
    refs = args.dataset / "holdout-refs"
    clips, digest = load_clips(refs, len(manifest["holdout_clips"]))
    if digest != manifest["holdout_digest"]:
        raise ValueError("留出集与清单不符")
    up = pinned("mozi_rl", args.upstream)
    prepare_local_commands(up, clips)
    target_hash = attach(args.targets, refs, clips, Scene(up), reset_from_targets=True)
    scene = Scene(up, actuator=args.actuator, contact_reset=True, leg_command_speed=11.,
                  integration_steps=args.integration_steps)
    if args.quiet_legs:
        from .mozi_stance_control import prepare_stance_control
        if args.centroid_preview:
            from .mozi_centroid_preview import apply_preview
            apply_preview(clips, scene.model, args.centroid_preview)
        prepare_stance_control(clips, scene.model, args.transfer_lead, args.stop_preview,
                               yaw_compensation=args.yaw_compensation, ankle_speed=args.ankle_speed,
                               swing_roll=args.swing_roll_feedback,
                               recovery=args.tilt_recovery,
                               stride_feedback=args.stride_feedback,
                               brake_speed=args.brake_speed,
                               brake_balance=args.brake_balance,
                               preview_radius=args.transfer_preview_radius,
                               still_heading=args.still_heading, reduce_roll=args.reduce_ankle_roll)
    report = dict(holdout_digest=digest, targets_sha256=target_hash,
                  quiet_legs=args.quiet_legs, transfer_lead=args.transfer_lead,
                  stop_preview=args.stop_preview, yaw_compensation=args.yaw_compensation,
                  ankle_speed=args.ankle_speed,
                  still_heading=args.still_heading,
                  swing_roll_feedback=args.swing_roll_feedback,
                  tilt_recovery=args.tilt_recovery,
                  stride_feedback=args.stride_feedback,
                  brake_speed=args.brake_speed,
                  brake_balance=args.brake_balance,
                  transfer_preview_radius=args.transfer_preview_radius,
                  centroid_preview=args.centroid_preview,
                  reduce_ankle_roll=args.reduce_ankle_roll,
                  integration_steps=args.integration_steps, integration_ms=scene.model.opt.timestep * 1000.,
                  diagnostic_only=args.integration_steps != 1,
                  threshold_deg=5., actuator=args.actuator, flex=args.plastic_flex,
                  flex_seed=args.flex_seed, checkpoints={})
    for ck in args.checkpoints:
        state = torch.load(ck, map_location="cpu", weights_only=True)
        if (state["layout"] != TINY_SONIC_LAYOUT or state["clips_sha256"] != manifest["train_digest"]
                or ck.stem in report["checkpoints"]):
            raise ValueError(f"权重布局或训练集不符，或权重名称重复 {ck}")
        agent = TinySonicAgent().eval()
        agent.load_state_dict(state["agent"])
        with torch.inference_mode():
            rows = [measure(scene, agent, c, a, b, plastic_flex=args.plastic_flex, seed=args.flex_seed)
                    for c in clips
                    for a, b in quiet_intervals(c.qvel, c.stance)]
        if not rows:
            raise ValueError("无静站区间")
        angles = np.asarray([s[1:3] for r in rows for s in r["samples"]]).reshape(-1, 2)
        totals = dict(**heading_counts(angles), expected=sum(r["expected"] for r in rows),
                      windows=len(rows), falls=sum(r["fall"] is not None for r in rows),
                      double_contact=sum(r["double_contact"] for r in rows),
                      initial_match=sum(r["initial_contact"] for r in rows))
        report["checkpoints"][ck.stem] = dict(sha256=sha256(ck.read_bytes()).hexdigest(),
                                              totals=totals, windows=rows)
        print(ck.stem, totals, flush=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
