"""按连续双支撑时段减小腿部残差，按接触计划提前侧向移重。"""
import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter1d

from .mozi_stance_heading import still_frames
from .mozi_step_transfer import transfer_curve


def _ramp(mask, frames=6):
    if mask.all():
        return np.ones(len(mask))
    u = np.minimum(distance_transform_edt(mask) / frames, 1.)
    return u * u * (3. - 2. * u)


def stance_schedule(velocity, stance, lead=0):
    """只依赖参考动作。过渡在静站区间内完成，移重前馈在静站时归零。"""
    if type(lead) is not int or not 0 <= lead <= 6:
        raise ValueError("移重预览需要 0 至 6 个控制周期")
    quiet = still_frames(velocity, stance)
    scale = 1. - _ramp(quiet)
    shift = np.zeros(len(scale))
    if lead:
        curve = transfer_curve(stance)
        future = curve[np.minimum(np.arange(len(scale)) + lead, len(scale) - 1)]
        # 以现有平地参考的侧移幅度为尺度，只补偿相位差，不叠加完整移重量。
        shift = _ramp(~quiet) * np.clip(.38 * .75 * (future - curve), -.12, .12)
    return scale, shift


def stop_schedule(velocity, stance, yaw):
    """双脚支撑进入静站前，提前六帧收敛残差，双髋偏航预览三帧。"""
    quiet = still_frames(velocity, stance)
    yaw = np.asarray(yaw, dtype=float)
    if yaw.shape != (len(quiet), 2) or not np.isfinite(yaw).all():
        raise ValueError("需要每帧左右髋偏航参考")
    double = np.asarray(stance, dtype=bool).all(axis=1)
    expanded = quiet.copy()
    scale_mask = quiet.copy()
    feed = np.zeros_like(yaw)
    indices = np.arange(len(quiet))
    for gap in range(1, 11):
        extend = ~expanded[:-1] & expanded[1:] & double[:-1]
        selected = indices[:-1][extend]
        if gap <= 6:
            scale_mask[selected] = True
        # 只预览即将停下的方向，不跨越支撑切换和停步边界。
        u = min(1., (11 - gap) / 5.)
        delta = yaw[selected + min(gap, 3)] - yaw[selected]
        feed[selected] = u * u * (3. - 2. * u) * np.clip(delta, -.12, .12)
        expanded[selected] = True
    return 1. - _ramp(scale_mask), feed


def yaw_schedule(command, stance, scale):
    """用参考的支撑次序估计交替偏航，只给向前慢走叠加髋部补偿。"""
    st = np.asarray(stance)
    local = np.asarray(command, dtype=float)
    scale = np.asarray(scale, dtype=float)
    if (st.ndim != 2 or st.shape[1] != 2 or not len(st)
            or not np.isin(st, [0, 1]).all() or not st.any(axis=1).all()
            or local.ndim != 2 or local.shape[0] != len(st) or local.shape[1] < 22
            or not np.isfinite(local[:, 19:22]).all() or scale.shape != (len(st),)
            or not np.isfinite(scale).all() or not ((scale >= 0.) & (scale <= 1.)).all()):
        raise ValueError("偏航补偿需要同长的参考速度、支撑标注和静站缩放")
    forward = gaussian_filter1d(local[:, 19], 4., mode="nearest")
    turn = gaussian_filter1d(np.abs(local[:, 21]), 5., mode="nearest")
    active = (np.clip((forward - .055) / .085, 0., 1.)
              * np.clip((1.15 - turn) / .65, 0., 1.) * scale)
    # 先积分得到角度，再扣除慢变分量，避免不等长单支撑造成累积偏移。
    support = st[:, 0].astype(float) - st[:, 1]
    integral = np.cumsum(gaussian_filter1d(support, 3., mode="nearest"))
    oscillation = (integral - gaussian_filter1d(integral, 18., mode="nearest")) / 10.
    return np.clip(.11 * oscillation, -.14, .14) * active


def ankle_schedule(command, scale):
    """从离线参考提取前进速度，并在静站、后退和快速转向时关闭踝部反馈。"""
    local = np.asarray(command, dtype=float)
    scale = np.asarray(scale, dtype=float)
    if (local.ndim != 2 or not len(local) or local.shape[1] < 22
            or not np.isfinite(local[:, 19:22]).all() or scale.shape != (len(local),)
            or not ((scale >= 0.) & (scale <= 1.)).all()):
        raise ValueError("踝部反馈需要同长的参考命令和静站缩放")
    forward = gaussian_filter1d(local[:, 19], 5., mode="nearest")
    turn = gaussian_filter1d(np.abs(local[:, 21]), 6., mode="nearest")
    active = (np.clip((forward - .065) / .095, 0., 1.)
              * np.clip((1.05 - turn) / .65, 0., 1.) * scale)
    return np.column_stack((active, forward))


def ankle_feedback(previous, command, measured):
    """50 Hz 低通速度误差和双踝俯仰偏移，误差状态由各环境独立维护。"""
    active, expected = command
    error = .86 * previous + .14 * np.clip((expected - measured) / .16, -.5, 1.25)
    return error, -.030 * (error * active)


def still_heading_feedback(action, yaw_ids, forward, feet, limit, previous=None):
    """静站时用当前躯干与双脚的水平朝向修正髋偏航，保留自然的小角度偏差。"""
    angle = np.arctan2(feet[:, 1], feet[:, 0]) - np.arctan2(forward[1], forward[0])
    angle = np.arctan2(np.sin(angle), np.cos(angle))
    measured = angle.copy()
    if previous is not None:
        change = angle - previous
        change = np.arctan2(np.sin(change), np.cos(change))
        angle = angle + np.clip(change, -np.radians(3.), np.radians(3.))
    error = np.sign(angle) * np.clip(abs(angle) - np.radians(0.5), 0., np.radians(5.))
    result = action.copy()
    result[yaw_ids] = np.clip(action[yaw_ids] - error, -limit, limit)
    return result, measured


def ankle_roll_weight(command, scale):
    """按平滑的局部前进和转向速度，限定双踝同向侧摆衰减的适用范围。"""
    local = np.asarray(command, dtype=float)
    scale = np.asarray(scale, dtype=float)
    if (local.ndim != 2 or not len(local) or local.shape[1] < 22 or scale.shape != (len(local),)
            or not np.isfinite(local[:, 19:22]).all() or not ((0. <= scale) & (scale <= 1.)).all()):
        raise ValueError("双踝侧摆需要逐帧速度和静站过渡比例")
    forward = gaussian_filter1d(local[:, 19], 5., mode="nearest")
    turn = gaussian_filter1d(np.abs(local[:, 21]), 6., mode="nearest")
    return np.clip((forward - .045) / .085, 0., 1.) * np.clip((1.3 - turn) / .75, 0., 1.) * scale


def reduce_ankle_roll(action, ids, weight, limit):
    """只减小两踝侧摆残差的共同部分。保留左右差值，再应用动作限幅。"""
    if weight == 0.:
        return action
    result = action.copy()
    roll = action[ids].astype(float)
    result[ids] = np.clip(roll - .5 * weight * roll.mean(), -limit, limit)
    return result


def braking_envelope(velocity, stance):
    """在持续低速双支撑之前渐入，开始停稳后渐出。不依赖评测窗口。"""
    v = np.asarray(velocity, dtype=float)
    st = np.asarray(stance)
    if (v.ndim != 2 or v.shape[1] < 6 or not len(v) or not np.isfinite(v).all()
            or st.shape != (len(v), 2) or not np.isin(st, [0, 1]).all()):
        raise ValueError("需要逐帧速度和左右脚支撑标注")
    speed = np.linalg.norm(gaussian_filter1d(v[:, :2], 6., axis=0, mode="nearest"), axis=1)
    low = (speed < .07) & st.all(axis=1)
    weight = np.zeros(len(v))
    for start, end in np.flatnonzero(np.diff(np.r_[False, low, False])).reshape(-1, 2):
        if end - start < 18 or start == 0:
            continue
        begin = max(0, start - 80)
        if speed[begin:start].max() < .10:
            continue
        span = np.arange(begin, min(end, start + 25))
        alpha = np.minimum(np.clip((span - start + 80) / 12., 0., 1.),
                           np.clip((min(end, start + 25) - span) / 10., 0., 1.))
        weight[span] = np.maximum(weight[span], alpha * alpha * (3. - 2. * alpha))
    return weight


def braking_speed(action, legs, previous, desired, measured, weight, limit):
    """仅用近期局部前向速度，在停步前补偿欠速。跨回合清空状态。"""
    if weight <= 0.:
        return action, 0.
    memory = .80 * previous + .20 * (desired - measured)
    advance = np.clip(memory - .035, 0., .24)
    if advance == 0.:
        return action, memory
    change = .15 * advance * weight
    output = action.copy()
    output[legs[:, 4]] -= change
    output[legs[:, 0]] += change
    return np.clip(output, -limit, limit), memory


def braking_feedback(action, legs, up, desired_up, omega, desired_omega, weight, limit):
    """以后仰误差和机身角速度预测 60 毫秒后的偏差，髋踝施加相反的修正。"""
    # 局部竖直方向的第一分量为负俯仰角的正弦，角速度取机身 y 轴。
    error = desired_up[0] - up[0] + .06 * (omega[1] - desired_omega[1])
    if error >= -.105 or weight <= 0.:
        return action
    delta = max(-.22, .45 * (error + .105)) * weight
    output = action.copy()
    output[legs[:, 4]] += delta
    output[legs[:, 0]] -= delta
    return np.clip(output, -limit, limit)


def swing_roll_schedule(command, stance, scale):
    """用前进速度和转向幅度选择慢走摆动相，右脚摆动为正。"""
    cmd = np.asarray(command)
    st = np.asarray(stance)
    scale = np.asarray(scale)
    if (cmd.ndim != 2 or not len(cmd) or cmd.shape[1] < 22 or not np.isfinite(cmd[:, 19:22]).all()
            or st.shape != (len(cmd), 2) or not np.isin(st, [0, 1]).all() or not st.any(axis=1).all()
            or scale.shape != (len(cmd),) or not ((scale >= 0.) & (scale <= 1.)).all()):
        raise ValueError("需要对齐的局部速度、支撑相和静站权重")
    turn = gaussian_filter1d(abs(cmd[:, 21]), 5.)
    forward = gaussian_filter1d(cmd[:, 19], 5.)
    gate = np.clip((forward - .045) / .08, 0., 1.) * np.clip((1.2 - turn) / .6, 0., 1.) * scale
    profiles = np.zeros(st.shape)
    for side in range(2):
        swing = ~st[:, side].astype(bool)
        for start, end in np.flatnonzero(np.diff(np.r_[False, swing, False])).reshape(-1, 2):
            if end - start < 6:
                continue
            u = (np.arange(start, end) - start + .5) / (end - start)
            profiles[start:end, side] = np.minimum(1., np.minimum(u, 1. - u) * 5.)
    weights = gaussian_filter1d(profiles, 1.25, axis=0) * gate[:, None]
    return weights[:, 0] - weights[:, 1]


def swing_roll_feedback(action, legs, phase, error, braking, limit):
    """只在机身侧倾压低摆动脚时纠偏。减速阶段逐步交还给停步控制。"""
    delta = phase * np.clip(np.sign(phase) * error - .025, 0., .2) * .50
    delta *= 1. - braking
    if delta == 0.:
        return action
    output = action.copy()
    output[legs[:, 1]] -= delta
    output[legs[:, 5]] += delta
    return np.clip(output, -limit, limit)


def pitch_recovery(action, legs, reference, up, omega, previous, moving, braking, limit):
    """在原屈膝回正后，按预测前倾程度追加俯仰补偿。"""
    result, risk = tilt_recovery(action, legs, reference, up, omega, previous, moving, braking, limit)
    weight = np.clip((-up[0] + .095 * omega[1] - .17) / .19, 0., 1.) * moving * (1. - braking)
    if weight <= 0.:
        return result, risk
    out = result.copy()
    out[legs[:, 4]] += .28 * weight
    return np.clip(out, -limit, limit), risk


def step_recovery(action, legs, reference, up, omega, previous, moving, braking, limit):
    """用训练集拟合的倾角反馈保留部分前后步幅，避免回正时过早收回前脚。"""
    look = 0.07728999765599791
    pitch = -up[0] + look * omega[1]
    roll = up[1] + look * omega[0]
    risk = max(np.clip((np.hypot(pitch, roll) - 0.11581480275454276) / .18, 0., 1.),
               0.949581872840051 * previous)
    blend = risk * 0.8803375079138658 * moving * (1. - braking)
    if blend <= 0.:
        return action, risk
    p = np.clip(pitch, -.43, .43)
    r = np.clip(roll, -.43, .43)
    width = 0.04266207921670344
    target = np.array([[-.35, -width, 0., .70, -.35, width],
                       [-.35, width, 0., .70, -.35, -width]], dtype=reference.dtype)
    # 髋角加半个膝角近似整条腿的前后朝向，去掉共同弯曲分量。
    step = reference[:, 0] + .5 * reference[:, 3]
    stride = 0.39580290041903676 * np.clip(step - step.mean(), -.30, .30)
    bend = 0.2733965695278493 + (-0.3460707784749352) * abs(p)
    target[:, 0] += stride - 0.9131169012081168 * p - .5 * bend
    target[:, 3] += bend
    target[:, 4] += -stride + (0.7498011623166464) * p - .5 * bend
    target[:, 1] += 0.11423962970480683 * r
    target[:, 5] += -0.03931007079083367 * r
    result = action.copy()
    result[legs] += blend * (target - (reference + result[legs]))
    return np.clip(result, -limit, limit), risk


def tilt_recovery(action, legs, reference, up, omega, previous, moving, braking, limit,
                  threshold=.16, strength=.75):
    """用 55 毫秒的俯仰和侧倾预测触发屈膝回正，仍由舵机执行并遵守限速。"""
    pitch = -up[0] + .055 * omega[1]
    roll = up[1] + .055 * omega[0]
    risk = max(np.clip((np.hypot(pitch, roll) - threshold) / .18, 0., 1.), .91 * previous)
    blend = risk * strength * moving * (1. - braking)
    if blend <= 0.:
        return action, risk
    # 各腿按髋俯仰、侧摆、偏航、膝、踝俯仰、侧摆排列，右腿在前。
    target = np.array([[-.35, -.085, 0., .70, -.35, .085],
                       [-.35, .085, 0., .70, -.35, -.085]], dtype=reference.dtype)
    target[:, 4] += .55 * np.clip(pitch, -.4, .4)
    target[:, 5] += .55 * np.clip(roll, -.4, .4)
    result = action.copy()
    result[legs] += blend * (target - (reference + result[legs]))
    return np.clip(result, -limit, limit), risk


def prepare_stance_control(clips, model, lead=0, stop_preview=False, *, yaw_compensation=False,
                           ankle_speed=False, still_heading=False, reduce_roll=False, preview_radius=0,
                           brake_balance=False, brake_speed=False, swing_roll=False, recovery=False,
                           stride_feedback=False):
    if stride_feedback and not brake_balance:
        raise ValueError("慢走反馈需要减速权重")
    if recovery not in (None, False, True, "crouch", "step", "pitch"):
        raise ValueError("未知的倾斜恢复模式")
    if recovery and not brake_balance:
        raise ValueError("倾斜恢复需要停步控制的减速权重")
    if swing_roll and not brake_balance:
        raise ValueError("摆动脚侧倾纠偏需要停步控制的减速权重")
    if brake_speed and not brake_balance:
        raise ValueError("停步速度补偿需要启用后仰纠偏")
    legs = np.array([[model.actuator(side + "_" + name).id for name in
                      ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
                     for side in ("right", "left")])
    for clip in clips:
        if clip.control_pose is None:
            raise ValueError("静站控制需要贴地参考")
        if preview_radius:
            from .mozi_transfer_preview import preview_command
            if not np.array_equal(clip.control_command[:, 19:21], clip.local_command[:, 19:21]):
                raise ValueError("换脚预览不能重复应用或与已有速度预览叠加")
            clip.control_command = preview_command(clip, preview_radius)
        scale, shift = stance_schedule(clip.qvel, clip.stance, lead)
        feed = None
        if stop_preview:
            qids = model.jnt_qposadr[model.actuator_trnid[legs[:, 2], 0]]
            scale, feed = stop_schedule(clip.qvel, clip.stance, clip.control_pose[:, qids])
        clip.yaw_offset = (yaw_schedule(clip.local_command, clip.stance, scale)
                           if yaw_compensation else None)
        clip.stance_control = (legs, scale, shift, feed)
        clip.braking_weight = braking_envelope(clip.qvel, clip.stance) if brake_balance else None
        clip.brake_speed = brake_speed
        clip.tilt_recovery = recovery
        clip.speed_recovery = stride_feedback == "speed"
        if stride_feedback:
            from .mozi_stride_feedback import stride_profile
            if stride_feedback not in (True, "raw", "upright", "speed", "phase"):
                raise ValueError("未知的慢走反馈模式")
            clip.stride_profile = stride_profile(
                clip.control_command, clip.stance, clip.up if stride_feedback in ("upright", "speed", "phase") else None)
        else:
            clip.stride_profile = None
        clip.phase_offsets = None
        if stride_feedback == "phase":
            from .mozi_phase_lead import phase_offsets
            clip.phase_offsets = phase_offsets(
                clip.control_command[:, legs], clip.stance, clip.stride_profile, scale, clip.braking_weight)
        clip.swing_roll = swing_roll_schedule(clip.control_command, clip.stance, scale) if swing_roll else None
        clip.ankle_command = ankle_schedule(clip.local_command, scale) if ankle_speed else None
        clip.heading_mask = still_frames(clip.qvel, clip.stance) if still_heading else None
        clip.ankle_roll_weight = ankle_roll_weight(clip.local_command, scale) if reduce_roll else None


def apply_stance_control(action, schedule, tick, limit):
    """仅修改指令残差。保留后续关节限位、限速和舵机动力学。"""
    legs, scale, shift, feed = schedule
    preview = feed is not None and feed[tick].any()
    if scale[tick] == 1. and shift[tick] == 0. and not preview:
        return action
    result = action.copy()
    result[legs] *= scale[tick]
    if preview:
        result[legs[:, 2]] = np.clip(result[legs[:, 2]] + feed[tick], -limit, limit)
    if shift[tick]:
        result[legs[:, 1]] += shift[tick]
        result[legs[:, 5]] -= shift[tick]
        result[legs] = np.clip(result[legs], -limit, limit)
    return result
