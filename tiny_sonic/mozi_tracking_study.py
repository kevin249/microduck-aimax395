"""Freeze short held-out windows and compare MOZI controllers without root assistance."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
import torch

from .mozi_mocap_reference import CONTROL_HZ
from .mozi_gravity import checkpoint_load_model, configured, dynamic_gain, prepare_gravity, settings
from .mozi_virtual_contact import LoadModel
from .mozi_bam import ACTUATORS, describe_actuator
from .mozi_flex import MODES, case_seed, describe_flex
from .mozi_mocap_train import (CONTACT_OBS, FOOT_ERROR_DIM, FOOT_ERROR_LAYOUT, LIMIT, LOCAL_LAYOUT, LOCAL_OBS,
                               OBS, ROUTE_ERROR_DIM, ROUTE_ERROR_LAYOUTS, STANCE_LAYOUT, TINY_SONIC_LAYOUT,
                               Episode, LocalEpisode, Scene, agent_factory, load_clips, prepare_local_commands)
from .mozi_walk_reference import _spans
from .mozi_virtual_contact import ContactModel, checkpoint_contact_mode
from .upstream import pinned


TICKS = 200
PHASES = ("walk", "stop", "turn")
LOCAL_LAYOUTS = (LOCAL_LAYOUT, TINY_SONIC_LAYOUT, FOOT_ERROR_LAYOUT, *ROUTE_ERROR_LAYOUTS)
GATES = dict(speed_m_s=.12, yaw_rad_s=.65, feet_m=.055, joint_rad=.35,
             route_mean_m=.12, relative_walk_speed=.55, relative_turn_yaw=.60,
             stop_speed_m_s=.08)


def choose_windows(clip):
    smooth = gaussian_filter1d(clip.qvel[:, :2], 10., axis=0)
    speed = np.linalg.norm(smooth, axis=1)
    yaw = gaussian_filter1d(clip.qvel[:, 5], 8.)
    pace = ((speed > .10) & (np.abs(yaw) < .45)).astype(float)
    # Inputs around phase transitions remain available to the policy from the original clip.
    usable = slice(None, len(speed) - TICKS)
    walk = np.convolve(pace, np.ones(TICKS), mode="valid")[usable] / TICKS
    turn = np.abs(np.convolve(yaw, np.ones(TICKS), mode="valid")[usable]) / CONTROL_HZ
    stop = np.zeros_like(walk)
    stop_eval_ticks = {}
    for first, end in _spans((speed < .045) & (np.abs(yaw) < .25)):
        start = int(first) - 60
        if start >= 0 and start < len(stop) and end - first >= 30:
            if np.max(speed[max(0, first - 60):first]) > .10:
                stop[start] = min(int(end), start + TICKS + 1) - int(first)
                stop_eval_ticks[start] = [int(first), min(int(end), start + TICKS + 1)]
    for phase, score, threshold in (("walk", walk, .6), ("stop", stop, 30.), ("turn", turn, .9)):
        chosen = []
        for start in np.argsort(-score, kind="stable"):
            if score[start] < threshold:
                break
            if all(abs(start - old) >= TICKS for old in chosen):
                chosen.append(int(start))
                yield dict(clip=clip.name, phase=phase, start=int(start), stop=int(start + TICKS),
                           stop_interval=stop_eval_ticks.get(int(start)) if phase == "stop" else None)
                if len(chosen) == 2:
                    break


def freeze(train_clips, holdout_clips, train_digest, holdout_digest, path):
    prefix = lambda clip: clip.name.partition("_")[0]
    training = {prefix(clip) for clip in train_clips}
    held = {prefix(clip) for clip in holdout_clips}
    if training & held:
        raise ValueError("training and holdout share motion takes")
    windows = [case for clip in holdout_clips for case in choose_windows(clip)]
    for phase in PHASES:
        if not any(case["phase"] == phase for case in windows):
            raise ValueError(f"holdout has no suitable {phase} windows")
    data = dict(train_digest=train_digest, holdout_digest=holdout_digest, seed=42, horizon_ticks=TICKS,
                train_clips=[c.name for c in train_clips], holdout_clips=[c.name for c in holdout_clips],
                gates=GATES, windows=windows)
    payload = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    with path.open("x", encoding="utf-8") as file:
        file.write(payload)
    print(json.dumps({phase: sum(w["phase"] == phase for w in windows) for phase in PHASES}), flush=True)


_state = None


def _init(upstream, clips, checkpoints, plastic_flex="rigid", flex_seed=42, actuator="position", contact_reset=False,
          leg_command_speed=None, contact_model=None, load_model=None):
    global _state
    agents = {}
    for name, checkpoint in checkpoints.items():
        layout = checkpoint["layout"]
        local = layout in LOCAL_LAYOUTS
        obs_size = LOCAL_OBS if local else OBS + CONTACT_OBS
        if layout == FOOT_ERROR_LAYOUT:
            obs_size += FOOT_ERROR_DIM
        elif layout in ROUTE_ERROR_LAYOUTS:
            obs_size += ROUTE_ERROR_DIM
        actor = agent_factory(layout, obs_size)().eval()
        actor.load_state_dict(checkpoint["agent"])
        actor.step_turn = bool(checkpoint.get("training_actuator", {}).get("step_turn"))
        mode = checkpoint_contact_mode(checkpoint, contact_model, actuator)
        agents[name] = (actor, local, layout, mode, settings(checkpoint), checkpoint_load_model(checkpoint, load_model),
                        dynamic_gain(checkpoint))
    _state = (Scene(upstream, actuator=actuator, contact_reset=contact_reset, leg_command_speed=leg_command_speed),
              {clip.name: clip for clip in clips}, agents, plastic_flex, flex_seed, contact_model)


@torch.inference_mode()
def _rollout(case):
    scene, clips, agents, plastic_flex, flex_seed, contact_model = _state
    start, stop, phase = case["start"], case["stop"], case["phase"]
    results = {}
    for name, (agent, local, layout, contact_observation, control, load_model, strength) in agents.items():
        clip = configured(clips[case["clip"]], control, load_model, strength)
        if not agent.step_turn:
            clip.step_turn = None
        elif clip.step_turn is None:
            raise ValueError("分步转身检查点缺少对应的控制参考")
        cls = LocalEpisode if local else Episode
        body = cls(scene, plastic_flex=plastic_flex, flex_seed=case_seed(flex_seed, clip.name, start))
        body.observe_foot_error = layout == FOOT_ERROR_LAYOUT
        body.observe_route_error = layout in ROUTE_ERROR_LAYOUTS
        body.contact_observation = contact_observation
        body.contact_model = contact_model
        obs = body.reset(clip, start)
        first_fall = first_drift = None
        total = np.zeros(5)
        stop_speeds = []
        numeric = False
        while body.tick < stop:
            action = LIMIT * agent.actor(torch.from_numpy(obs)).tanh().numpy()
            _, error, stats = body.step(action)
            if stats is None:
                numeric = True
                break
            duration = (body.tick - start) / CONTROL_HZ
            if first_fall is None and error == "unexpected_fall":
                first_fall = duration
            if first_drift is None and body.drift_streak >= 10:
                first_drift = duration
            root, joint, _ = stats
            total += np.r_[body.local_errors(), root, joint]
            if case["stop_interval"] is not None:
                a, b = case["stop_interval"]
                if a <= body.tick < b:
                    stop_speeds.append(np.linalg.norm(body.data.qvel[:2]))
            obs = body.observation()
        steps = body.tick - start - int(numeric)
        means = total / max(1, steps)
        expected = clip.local_command[start + 1:stop + 1]
        speed_gate = GATES["speed_m_s"]
        yaw_gate = GATES["yaw_rad_s"]
        if phase == "walk":
            desired = np.linalg.norm(expected[:, 19:21], axis=1).mean()
            speed_gate = min(speed_gate, max(.045, GATES["relative_walk_speed"] * desired))
        elif phase == "turn":
            desired = np.abs(expected[:, 21]).mean()
            yaw_gate = min(yaw_gate, max(.22, GATES["relative_turn_yaw"] * desired))
        safe = not numeric and first_fall is None
        stop_speed = float(np.mean(stop_speeds)) if stop_speeds else None
        stop_pass = phase != "stop" or (stop_speed is not None and stop_speed <= GATES["stop_speed_m_s"])
        local_pass = (safe and means[0] <= speed_gate and means[1] <= yaw_gate and means[2] <= GATES["feet_m"]
                      and means[4] ** .5 <= GATES["joint_rad"] and stop_pass)
        route_pass = (safe and first_drift is None and means[3] <= GATES["route_mean_m"]
                      and means[4] ** .5 <= GATES["joint_rad"])
        results[name] = dict(no_fall=bool(safe), local_pass=bool(local_pass), route_pass=bool(route_pass),
                             numeric=numeric, first_fall_s=first_fall, first_drift_s=first_drift,
                             simulated_s=steps / CONTROL_HZ, local_speed_mae=float(means[0]),
                             yaw_rate_mae=float(means[1]), feet_mae_m=float(means[2]), route_mae_m=float(means[3]),
                             joint_rmse_rad=float(means[4] ** .5), stop_speed_mae=stop_speed)
        if scene.leg_actuators is not None:
            results[name]["command_slew"] = dict(peak_rad_s=body.command_speed_peak, clipped=body.command_slew_samples)
        if body.reset_metrics is not None:
            results[name]["contact_reset"] = body.reset_metrics
        if clip.step_turn is not None:
            gate = body.turn_gate
            results[name]["step_turn"] = dict(delayed_ticks=gate.delayed, confirmed=gate.confirmed,
                                                expired=gate.expired,
                                                active_ticks=int(clip.step_turn.active[start+1:stop+1].sum()))
        if body.drive is not None:
            results[name]["actuator"] = body.drive.metrics()
        if body.flex is not None:
            results[name]["flex"] = body.flex.metrics()
    return dict(**case, modes=results)


def summarize(results, labels):
    groups = {}
    for phase in (*PHASES, "all"):
        windows = [row for row in results if phase == "all" or row["phase"] == phase]
        groups[phase] = dict(windows=len(windows), modes={})
        for label in labels:
            values = [r["modes"][label] for r in windows]
            groups[phase]["modes"][label] = dict(
                **{key: sum(v[key] for v in values) for key in ("no_fall", "local_pass", "route_pass", "numeric")},
                median_survival_s=float(np.median([v["first_fall_s"] if v["first_fall_s"] is not None
                                                   else v["simulated_s"] for v in values])),
                mean_local_speed_mae=float(np.mean([v["local_speed_mae"] for v in values])),
                mean_route_mae_m=float(np.mean([v["route_mae_m"] for v in values])),
            )
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "evaluate"))
    parser.add_argument("train_refs", type=Path)
    parser.add_argument("holdout_refs", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--upstream", type=Path)
    parser.add_argument("--checkpoint", type=Path, nargs="+")
    parser.add_argument("--study-seed", type=int, help="复验该随机种子的检查点，使用同一套冻结留出窗口")
    parser.add_argument("--report", type=Path)
    parser.add_argument("--load-model", type=Path, help="动态补偿使用的连续载荷回归模型")
    parser.add_argument("--contact-model", type=Path, help="虚拟触地策略使用的估计器权重")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--leg-command-speed", type=float)
    parser.add_argument("--sole-targets", type=Path)
    parser.add_argument("--reset-from-targets", action="store_true")
    parser.add_argument("--quiet-legs", action="store_true")
    parser.add_argument("--stop-preview", action="store_true")
    parser.add_argument("--transfer-lead", type=int, choices=range(7), default=0)
    parser.add_argument("--contact-reset", action="store_true")
    parser.add_argument("--actuator", choices=ACTUATORS, default="position")
    parser.add_argument("--plastic-flex", choices=MODES, default="rigid")
    parser.add_argument("--flex-seed", type=int, default=42)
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
    args = parser.parse_args()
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
    if (args.quiet_legs and not args.sole_targets) or ((args.transfer_lead or args.stop_preview) and not args.quiet_legs):
        parser.error("--quiet-legs 需要 --sole-targets，预览控制需要 --quiet-legs")
    if args.reset_from_targets and (not args.contact_reset or not args.sole_targets):
        parser.error("--reset-from-targets 需要 --contact-reset 和 --sole-targets")
    if args.leg_command_speed is not None and (not np.isfinite(args.leg_command_speed) or args.leg_command_speed <= 0):
        parser.error("--leg-command-speed 须为有限正数")
    if args.flex_seed < 0:
        parser.error("flex seed must be nonnegative")
    train_clips, train_digest = load_clips(args.train_refs, 9)
    clips, holdout_digest = load_clips(args.holdout_refs, 3)
    if args.mode == "freeze":
        freeze(train_clips, clips, train_digest, holdout_digest, args.manifest)
        return
    if args.upstream is None or not args.checkpoint or args.report is None:
        parser.error("evaluate requires --upstream, --checkpoint, and --report")
    raw = args.manifest.read_bytes()
    manifest = json.loads(raw)
    if (manifest["train_digest"], manifest["holdout_digest"], manifest["gates"]) != (
            train_digest, holdout_digest, GATES):
        raise ValueError("reference library or gates differ from the frozen study")
    expected_seed = manifest["seed"] if args.study_seed is None else args.study_seed
    pairs = {}
    for path in args.checkpoint:
        state = torch.load(path, map_location="cpu", weights_only=True)
        if (state["clips_sha256"] != train_digest or state["seed"] != expected_seed
                or state["layout"] not in (STANCE_LAYOUT, *LOCAL_LAYOUTS)):
            raise ValueError(f"checkpoint not from the proposed training split and seed: {path}")
        pairs[path.stem] = state
    imitation = {
        name: dict(rounds=state["imitation_rounds"], source_updates=state["source_updates"],
                   teacher_sha256=state["teacher_sha256"])
        for name, state in pairs.items()
        if state.get("updates") == 0 and state.get("imitation_rounds", 0) > 0
    }
    # 示教检查点只保存监督训练轮数，无法从中计算采样预算。
    budgets = {
        name: None if name in imitation else state["envs"] * state["horizon"] * state["updates"]
        for name, state in pairs.items()
    }
    if imitation and len(pairs) > 1:
        parser.error("示教检查点需要逐个验收，监督训练预算由训练记录单独核对")
    if len(set(budgets.values())) != 1:
        raise ValueError("checkpoints do not share a simulation sample budget")
    contact_model = ContactModel.load(args.contact_model) if args.contact_model else None
    contact_modes = {name: checkpoint_contact_mode(state, contact_model, args.actuator) for name, state in pairs.items()}
    upstream = pinned("mozi_rl", args.upstream)
    prepare_local_commands(upstream, clips)
    targets_hash = None
    if args.sole_targets:
        if any(s["layout"] not in LOCAL_LAYOUTS for s in pairs.values()):
            parser.error("sole targets require local tracking")
        from .mozi_sole_targets import attach
        targets_hash = attach(args.sole_targets, args.holdout_refs, clips, Scene(upstream),
                              reset_from_targets=args.reset_from_targets)
        if args.quiet_legs:
            from .mozi_stance_control import prepare_stance_control
            if args.centroid_preview:
                from .mozi_centroid_preview import apply_preview
                apply_preview(clips, Scene(upstream, actuator="bam").model, args.centroid_preview)
            prepare_stance_control(clips, Scene(upstream).model, args.transfer_lead, args.stop_preview,
                                   yaw_compensation=args.yaw_compensation, ankle_speed=args.ankle_speed,
                                   swing_roll=args.swing_roll_feedback,
                                   recovery=args.tilt_recovery,
                                   stride_feedback=args.stride_feedback,
                                   brake_speed=args.brake_speed,
                                   brake_balance=args.brake_balance,
                                   preview_radius=args.transfer_preview_radius,
                                   still_heading=args.still_heading, reduce_roll=args.reduce_ankle_roll)
    controls = {name: settings(state) for name, state in pairs.items()}
    step_turn = {name: bool(state.get("training_actuator", {}).get("step_turn")) for name, state in pairs.items()}
    if any(step_turn.values()):
        from .mozi_step_turn import prepare_step_turn
        if not (args.quiet_legs and args.leg_command_speed and args.sole_targets):
            parser.error("分步转身需要足底目标、支撑控制和腿部限速")
        scene = Scene(upstream)
        for clip in clips:
            prepare_step_turn(scene, clip, args.leg_command_speed)
    load_model = LoadModel.load(args.load_model) if args.load_model else None
    models = {name: checkpoint_load_model(state, load_model) for name, state in pairs.items()}
    if any(control[0] and models[name] is None for name, control in controls.items()):
        if args.actuator == "position":
            parser.error("重力前馈复验需要 BAM")
        prepare_gravity(Scene(upstream, actuator="bam"), clips, LIMIT)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init,
                             initargs=(upstream, clips, pairs, args.plastic_flex, args.flex_seed, args.actuator,
                                       args.contact_reset, args.leg_command_speed, contact_model, load_model)) as pool:
        results = list(pool.map(_rollout, manifest["windows"]))
    summary = summarize(results, pairs)
    report = dict(manifest_sha256=sha256(raw).hexdigest(), study_seed=expected_seed, budgets=budgets,
                  summary=summary, windows=results,
                  contact_observations=contact_modes, step_turn=step_turn,
                  controls={k: dict(gravity_compensation=g, residual_scale=s, dynamic_gravity=models[k] is not None,
                                    dynamic_gain=dynamic_gain(pairs[k]),
                                    load_model_sha256=models[k].digest if models[k] else None)
                            for k, (g,s) in controls.items()},
                  targets_sha256=targets_hash, leg_command_speed=args.leg_command_speed,
                  reset_from_targets=args.reset_from_targets,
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
                  contact_reset=args.contact_reset, actuator=describe_actuator(upstream, args.actuator, args.flex_seed),
                  flex=describe_flex(args.plastic_flex, args.flex_seed))
    if imitation:
        report["imitation_training"] = imitation
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
