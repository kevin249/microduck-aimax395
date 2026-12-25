"""用存档轨迹离线比较舵机力矩对足底承重估计的增益。"""

import argparse
from dataclasses import dataclass
import html
import json
from pathlib import Path

import numpy as np


HISTORY = (8, 5, 3, 1, 0)
LOAD_ON = .10
LOAD_OFF = .05
EVENT_MATCH_S = .20
SLIP_WINDOW_S = .20
RIDGE = .03
MODES = ("state", "legs", "all")
MODE_NAMES = {"state": "本体状态", "legs": "加双腿 12 轴力矩", "all": "加全身 19 轴力矩"}


@dataclass
class Recording:
    name: str
    actor: str
    hz: float
    fall_s: float
    actual_load: np.ndarray
    planned_stance: np.ndarray
    foot_world: np.ndarray
    foot_local_error: np.ndarray
    route_error: np.ndarray
    features: dict[str, np.ndarray]


def yaw(pose):
    w, x, y, z = pose[:, 3:7].T
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def rotate_to_heading(xy, heading):
    cosine, sine = np.cos(heading), np.sin(heading)
    return np.stack((xy[..., 0] * cosine + xy[..., 1] * sine,
                     -xy[..., 0] * sine + xy[..., 1] * cosine), axis=-1)


def gravity_projection(pose):
    w, x, y, z = pose[:, 3:7].T
    return np.column_stack((2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x*x + y*y)))


def history(matrix):
    ticks = np.arange(len(matrix))[:, None]
    indices = np.maximum(ticks - np.asarray(HISTORY), 0)
    return matrix[indices].reshape(len(matrix), -1)


def load_records(path):
    recordings = []
    with np.load(path, allow_pickle=False) as archive:
        metadata = json.loads(archive["metadata"].item())
        if metadata["schema"] != 1:
            raise ValueError("不支持的承重验证数据版本")
        for index, info in enumerate(metadata["clips"]):
            def array(field):
                data = archive[f"{index}_{field}"]
                if len(data) != info["frames"] or not np.isfinite(data).all():
                    raise ValueError(f'{info["name"]} 的 {field} 时间轴或数据有误')
                return data

            weight, hz = float(info["body_weight_n"]), float(info["hz"])
            if not np.isfinite([weight,hz]).all() or min(weight,hz) <= 0 or info["frames"] <= max(HISTORY):
                raise ValueError("录制体重、采样率或帧数有误")
            pose, reference = array("qpos_archived"), array("reference")
            heading, ref_heading = yaw(pose), yaw(reference)
            foot, ref_foot = array("foot_archived"), array("ref_foot_xy")
            actual_local = rotate_to_heading(foot - pose[:, None, :2], heading[:, None])
            reference_local = rotate_to_heading(ref_foot - reference[:, None, :2], ref_heading[:, None])
            body_velocity = array("root_velocity")
            angles, rate, torque = array("qj_act"), array("qvel_j"), array("motor_torque")
            names = info["joint_names"]
            leg_indices = [i for i, name in enumerate(names) if any(key in name for key in ("hip", "knee", "ankle"))]
            if angles.shape[1] != 19 or rate.shape != angles.shape or torque.shape != angles.shape or len(leg_indices)!=12:
                raise ValueError("MOZI 关节记录维度不符")
            state = np.column_stack((angles, rate, gravity_projection(pose),
                                     rotate_to_heading(body_velocity[:, :2], heading), body_velocity[:, 2:]))
            state_history, torque_history = history(state), history(torque)
            recordings.append(Recording(
                info["name"], str(info["actor"]), hz, float(info["fall_s"]), array("load_archived")/weight,
                array("stance_ref").astype(bool), foot, np.linalg.norm(actual_local-reference_local, axis=-1),
                np.linalg.norm(pose[:, :2]-reference[:, :2], axis=-1),
                {"state": state_history, "legs": np.column_stack((state_history, history(torque[:, leg_indices]))),
                 "all": np.column_stack((state_history, torque_history))},
            ))
    if len({record.name for record in recordings}) != len(recordings) or len({record.actor for record in recordings}) < 2:
        raise ValueError("需要互不重复并覆盖至少两个演员的录制")
    return metadata, recordings


def support_state(load):
    """连续两帧越过开关阈值才确认负重变化，时间记在确认帧。"""
    activity = load[0] >= LOAD_ON
    count = np.zeros(load.shape[1], dtype=int)
    states = np.empty_like(load, dtype=bool)
    for tick, value in enumerate(load):
        wanted = np.where(activity, value >= LOAD_OFF, value >= LOAD_ON)
        count = np.where(wanted == activity, 0, count + 1)
        changed = count >= 2
        activity[changed] = wanted[changed]
        count[changed] = 0
        states[tick] = activity
    return states


def transitions(state, entering):
    mask = (~state[:-1] & state[1:]) if entering else (state[:-1] & ~state[1:])
    return np.flatnonzero(mask) + 1


def match_transitions(truth, prediction, hz):
    # 按时间顺序先最大化匹配数，再最小化总绝对时差。
    matches = [[()] * (len(prediction) + 1) for _ in range(len(truth) + 1)]
    for i, actual in enumerate(truth, start=1):
        for j, estimate in enumerate(prediction, start=1):
            candidates = [matches[i-1][j], matches[i][j-1]]
            delay = int(estimate - actual)
            if abs(delay) <= EVENT_MATCH_S * hz:
                candidates.append(matches[i-1][j-1] + (delay,))
            matches[i][j] = max(candidates, key=lambda path: (len(path), -sum(map(abs, path))))
    delays = [delay / hz for delay in matches[-1][-1]]
    return delays, len(truth) - len(delays), len(prediction) - len(delays)


def event_metrics(truth, prediction, hz):
    delays, missed, extra, count = [], 0, 0, 0
    for side in range(2):
        for entering in (True, False):
            actual = transitions(truth[:, side], entering)
            estimate = transitions(prediction[:, side], entering)
            paired, lost, spurious = match_transitions(actual, estimate, hz)
            delays.extend(paired)
            missed += lost
            extra += spurious
            count += len(actual)
    return dict(delays_s=delays, truth_events=count, missed=missed, extra=extra)


def summarize_events(results):
    all_delays = np.array([x for result in results for x in result["delays_s"]])
    truth_events = sum(x["truth_events"] for x in results)
    under_40 = int((np.abs(all_delays) < .04).sum())
    return dict(truth_events=truth_events, matched=len(all_delays), missed=sum(x["missed"] for x in results),
                extra=sum(x["extra"] for x in results),
                abs_delay_median_ms=float(np.median(np.abs(all_delays))*1000) if len(all_delays) else None,
                abs_delay_p90_ms=float(np.quantile(np.abs(all_delays),.90)*1000) if len(all_delays) else None,
                abs_delay_under_40ms_fraction=under_40/truth_events if truth_events else None)


def foot_metrics(record):
    state = support_state(record.actual_load)
    landings = []
    for side in range(2):
        unloading = transitions(state[:, side], entering=False)
        for confirmation in transitions(state[:, side], entering=True):
            tick = int(confirmation) - 1
            later = unloading[unloading>confirmation]
            stop = min(len(state), tick+round(SLIP_WINDOW_S*record.hz)+1,
                       int(later[0])-1 if len(later) else len(state))
            feet = record.foot_world[tick:stop, side]
            landings.append(dict(side=("右", "左")[side], time_s=tick/record.hz,
                                 local_xy_error_m=float(record.foot_local_error[tick,side]),
                                 loaded_foot_displacement_max_m=float(np.linalg.norm(feet-feet[0], axis=1).max()),
                                 displacement_window_s=(len(feet)-1)/record.hz))
    return dict(clip=record.name, first_fall_s=record.fall_s,
                prefall_route_xy_mae_m=float(record.route_error.mean()), landings=landings,
                planned_vs_actual=event_metrics(record.planned_stance, state, record.hz))


def fit_predict(train, test, mode):
    x = np.concatenate([r.features[mode] for r in train])
    y = np.concatenate([r.actual_load for r in train])
    center, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-5] = 1.
    standardized = (x-center)/scale
    # 相同的岭回归、因果历史和正则预算，三组只差力矩输入。
    gram = standardized.T @ standardized / len(x)
    gram.flat[::len(gram)+1] += RIDGE
    weights = np.linalg.solve(gram, standardized.T @ (y-y.mean(axis=0)) / len(x))
    estimate = (test.features[mode]-center)/scale @ weights + y.mean(axis=0)
    return np.maximum(estimate, 0.)


def estimator_metrics(record, prediction):
    return dict(abs_error_bw=np.abs(prediction-record.actual_load), estimate=prediction,
                events=event_metrics(support_state(record.actual_load), support_state(prediction), record.hz))


def evaluate(recordings):
    individual = {mode: {} for mode in MODES}
    for test in recordings:
        train = [item for item in recordings if item.actor != test.actor]
        for mode in MODES:
            prediction = fit_predict(train, test, mode)
            individual[mode][test.name] = estimator_metrics(test, prediction)
    comparison, outputs = {}, {}
    for mode, scores in individual.items():
        errors = np.concatenate([item["abs_error_bw"] for item in scores.values()])
        distribution_error = []
        zero_estimate_frames = 0
        for record in recordings:
            # 滞回可让无载荷帧仍处于承重状态，载荷比例只在两脚当帧都有载荷时有意义。
            both = (support_state(record.actual_load) & (record.actual_load >= LOAD_OFF)).all(axis=1)
            truth, estimate = record.actual_load[both], scores[record.name]["estimate"][both]
            if len(truth):
                estimated_total = estimate.sum(axis=1)
                defined = estimated_total > 1e-8
                zero_estimate_frames += int((~defined).sum())
                share = estimate[defined, 1] / estimated_total[defined]
                truth_share = truth[defined, 1] / truth[defined].sum(axis=1)
                distribution_error.extend(np.abs(share - truth_share))
        events = summarize_events([item["events"] for item in scores.values()])
        comparison[mode] = dict(mae_bw=float(errors.mean()), per_foot_mae_bw=errors.mean(axis=0).tolist(),
                                double_support_left_share_mae=float(np.mean(distribution_error)) if distribution_error else None,
                                double_support_frames=len(distribution_error) + zero_estimate_frames,
                                double_support_zero_estimate_frames=zero_estimate_frames, events=events,
                                per_clip={clip: float(item["abs_error_bw"].mean()) for clip,item in scores.items()})
        outputs[mode] = {r.name:scores[r.name]["estimate"].tolist() for r in recordings}
    return comparison, outputs


def write_html(path, report):
    rows = []
    for mode, values in report["estimators"].items():
        ev = values["events"]
        delay = "无匹配" if ev["abs_delay_p90_ms"] is None else f'{ev["abs_delay_p90_ms"]:.0f} 毫秒'
        on_time = ev["abs_delay_under_40ms_fraction"]
        on_time_text = "无事件" if on_time is None else f"{on_time:.1%}"
        share_error = values["double_support_left_share_mae"]
        share_text = "无可比较帧" if share_error is None else f"{100 * share_error:.1f} 个百分点"
        rows.append(f'<tr><td>{MODE_NAMES[mode]}</td><td>{values["mae_bw"]:.1%}</td>'
                    f'<td>{ev["matched"]}/{ev["truth_events"]}</td><td>{ev["extra"]}</td><td>{delay}</td>'
                    f'<td>{on_time_text}</td><td>{share_text}</td></tr>')
    feet_rows = []
    for row in report["landing_stats"]:
        events = row["landings"]
        error = f'{np.median([x["local_xy_error_m"] for x in events])*100:.1f} 厘米' if events else "无事件"
        slip = f'{max(x["loaded_foot_displacement_max_m"] for x in events)*100:.1f} 厘米' if events else "无事件"
        window = f'{np.median([x["displacement_window_s"] for x in events])*1000:.0f} 毫秒' if events else "无事件"
        feet_rows.append(f'<tr><td>{html.escape(row["clip"])}</td><td>{len(events)}</td><td>{error}</td>'
                         f'<td>{slip}</td><td>{window}</td><td>{row["prefall_route_xy_mae_m"]:.3f} 米</td>'
                         f'<td>{row["first_fall_s"]:.2f} 秒</td></tr>')
    path.write_text(
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>MOZI 离线承重估计</title>'
        '<style>body{font:16px system-ui;margin:2rem;max-width:72rem}td,th{padding:.55rem;border-bottom:1px solid #ddd;text-align:left}</style>'
        '<h1>MOZI 离线承重估计</h1><p>使用已有仿真记录，按演员留出。载荷误差以体重归一化。'
        '信号来自 BAM 仿真模型。匹配时差只统计已匹配事件，小于 40 毫秒的比例以全部真值事件为分母。</p>'
        '<table><thead><tr><th>输入</th><th>每脚载荷平均绝对误差</th><th>匹配承重切换</th><th>误报切换</th><th>绝对时差 P90</th>'
        '<th>时差小于 40 毫秒的比例</th><th>双支撑左脚载荷占比误差</th>'
        '</tr></thead><tbody>'+''.join(rows)+'</tbody></table><h2>实测承重帧</h2>'
        '<p>承重进入用 10% 体重，离开用 5%，连续两帧确认。位移取连续承重时足端标记点在世界坐标中的移动，'
        '观察最多 0.20 秒。足端点也可能随脚掌滚动而移动。</p>'
        '<table><thead><tr><th>录制</th><th>落地事件</th><th>局部落点误差中位数</th><th>承重后位移最大值</th>'
        '<th>观察时长中位数</th><th>摔前路线误差</th><th>首次摔倒</th></tr></thead><tbody>'+''.join(feet_rows)+'</tbody></table></html>',
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path, help="含逐拍力矩和足底承重标签的 NPZ 档案")
    parser.add_argument("output", type=Path, help="输出目录")
    args = parser.parse_args()
    meta, recordings = load_records(args.dataset)
    estimators, signals = evaluate(recordings)
    report = dict(dataset=meta, estimators=estimators, estimated_load_bw=signals,
                  landing_stats=[foot_metrics(record) for record in recordings],
                  method=dict(split="按演员留出，不按随机帧切分", history_offsets=HISTORY, ridge=RIDGE,
                              support_threshold_bw=[LOAD_ON,LOAD_OFF], event_match_s=EVENT_MATCH_S,
                              foot_displacement_window_s=SLIP_WINDOW_S))
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output/"承重估计结果.json").write_text(json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)+"\n",
                                           encoding="utf-8")
    write_html(args.output/"承重估计审阅.html", report)
    for arm, result in estimators.items():
        print(arm, f'MAE {result["mae_bw"]:.2%}', result["events"])


if __name__ == "__main__":
    main()
