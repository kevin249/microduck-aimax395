"""按相同参考落脚时刻比较步幅和时序，输入按右脚、左脚排列。"""
import numpy as np


def capture_margins(com, planar_velocity, soles, support, gravity=9.81):
    """按质心速度方向比较线性倒立摆捕获点与两脚、支撑脚最前缘，单位米。

    鞋底点用世界坐标，地面高度为零。负数只表明此刻需要额外恢复动作，
    不代表必然摔倒。静止时没有投影方向，返回空值。
    """
    com = np.asarray(com, dtype=float)
    velocity = np.asarray(planar_velocity, dtype=float)
    contact = np.asarray(support)
    if (com.shape != (3,) or velocity.shape != (2,) or contact.shape != (2,)
            or not np.isfinite(com).all() or not np.isfinite(velocity).all()
            or not np.isin(contact, (0, 1)).all() or not contact.any() or len(soles) != 2
            or com[2] <= 0. or not np.isfinite(gravity) or gravity <= 0.):
        raise ValueError("需要正的质心高度和重力、水平速度及至少一只支撑脚")
    clouds = [np.asarray(p, dtype=float) for p in soles]
    if any(p.ndim != 2 or p.shape[1] != 3 or not len(p) or not np.isfinite(p).all() for p in clouds):
        raise ValueError("每只脚都需要有效的三维鞋底顶点")
    speed = np.linalg.norm(velocity)
    if speed < 1.e-8:
        return None
    capture = com[:2] + velocity * np.sqrt(com[2] / gravity)
    edge = np.array([np.max((p[:, :2] - capture) @ (velocity / speed)) for p in clouds])
    return float(edge.max()), float(edge[contact.astype(bool)].max())


def contact_motion(model, data, feet, floor, sites):
    """固定水平地面上每只脚的法向载荷、接触点水平速度、平均速率和脚底中心速度。

    按接触点法向力加权，输出列为 N、米/秒的 vx、vy、速率、中心 vx、vy。
    无载荷时接触速度列置零，汇总时必须用第一列筛选承重样本。
    """
    import mujoco as mj

    if len(feet) != len(sites) or len(set(feet)) != len(feet):
        raise ValueError("每个鞋底碰撞体需要对应一个中心测量点")
    jac = np.empty((3, model.nv))
    force = np.empty(6)
    result = np.zeros((len(feet), 6))
    index = {geom: i for i, geom in enumerate(feet)}
    for i, site in enumerate(sites):
        mj.mj_jacSite(model, data, jac, None, site)
        result[i, 4:] = jac[:2] @ data.qvel
    for i, contact in enumerate(data.contact):
        if contact.geom1 == floor:
            geom = contact.geom2
        elif contact.geom2 == floor:
            geom = contact.geom1
        else:
            continue
        if geom not in index:
            continue
        mj.mj_contactForce(model, data, i, force)
        load = float(abs(force[0] * contact.frame[2]))
        if not load:
            continue
        mj.mj_jac(model, data, jac, None, contact.pos, model.geom_bodyid[geom])
        v = jac[:2] @ data.qvel
        row = result[index[geom]]
        row[0] += load
        row[1:3] += load * v
        row[3] += load * np.linalg.norm(v)
    loaded = result[:, 0] > 0.
    result[loaded, 1:4] /= result[loaded, :1]
    return result


def landing_spacing(stance, spacing):
    """每次落脚的有符号间距。输入为右脚减左脚的躯干前向投影，单位米。"""
    st = np.asarray(stance)
    x = np.asarray(spacing, dtype=float)
    if (st.ndim != 2 or st.shape[1] != 2 or x.shape != (len(st),)
            or not np.isfinite(x).all() or not np.isin(st, [0, 1]).all()):
        raise ValueError("需要等长的双脚接地标注和有符号间距")
    st = st.astype(bool)
    tick, side = np.where(st[1:] & ~st[:-1])
    return x[tick + 1] * (1 - 2 * side)


def swing_loads(stance, loads, spacing, *, threshold=.20, min_ticks=6, margin=6):
    """按完整摆腿统计中段承重和计划落脚时的前后脚间距。

    姿态和支撑标注含初始帧。loads 按控制周期、物理子步、右左脚排列，
    已除以机身重量。先平均各子步再判断承重，避免用瞬时冲击代表整帧。
    spacing 是右脚减左脚沿水平前方的投影（米）。
    """
    st = np.asarray(stance)
    f = np.asarray(loads, dtype=float)
    x = np.asarray(spacing, dtype=float)
    if (st.ndim != 2 or st.shape[1] != 2 or len(st) < 2 or not np.isin(st, [0, 1]).all()
            or not st.any(axis=1).all() or x.shape != (len(st),) or not np.isfinite(x).all()
            or f.ndim != 3 or f.shape[0] != len(st) - 1 or f.shape[1] < 1 or f.shape[2] != 2
            or not np.isfinite(f).all() or (f < 0.).any() or not np.isfinite(threshold) or threshold < 0.
            or type(min_ticks) is not int or min_ticks < 1 or type(margin) is not int or margin < 0):
        raise ValueError("需要对齐的右左脚支撑标注、物理步载荷和逐帧脚距")
    avg = f.mean(axis=1)
    rows = []
    for side in (0, 1):
        swing = ~st[:, side].astype(bool)
        spans = np.flatnonzero(np.diff(np.r_[False, swing, False])).reshape(-1, 2)
        for start, end in spans:
            if start == 0 or end + margin >= len(st) or end - start < min_ticks:
                continue
            trim = (end - start) // 4
            # 控制帧 t 对应 loads[t-1]，复位帧没有受力样本。
            mid = avg[start + trim - 1:end - trim - 1, side]
            rows.append(dict(side=side, start=int(start), end=int(end),
                             mid_load=float(mid.mean()), loaded_fraction=float((mid > threshold).mean()),
                             landing_spacing_m=float(x[end] * (1 - 2 * side))))
    return sorted(rows, key=lambda row: row["end"])


def spacing_lag(target, measured, radius=9):
    """通过互相关估计帧差，正值表示实际较晚。无变化的窗口返回空值。"""
    x, y = np.asarray(target, dtype=float), np.asarray(measured, dtype=float)
    if (x.ndim != 1 or x.shape != y.shape or type(radius) is not int or radius < 0
            or len(x) < 2 * radius + 3 or not np.isfinite([x, y]).all()):
        raise ValueError("间距序列应等长、有限，且去除边界后至少保留三帧")
    middle = np.arange(radius, len(x) - radius)
    a = x[middle] - x[middle].mean()
    offsets = np.arange(-radius, radius + 1)
    b = y[offsets[:, None] + middle]
    b -= b.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(a) * np.linalg.norm(b, axis=1)
    if not (norm > 1.e-12).any():
        return None
    score = np.divide(b @ a, norm, out=np.full(len(offsets), -np.inf), where=norm > 1.e-12)
    best = np.flatnonzero(np.isclose(score, score.max(), atol=1e-12, rtol=0.))
    i = best[np.argmin(abs(offsets[best]))]
    return int(offsets[i]), float(score[i])


def support_progress(root_xy, feet_xy, direction, stance, loads):
    """将沿路线的净位移分为承重脚相对后扫、脚心移动和无明显承重三项。

    第 i 行载荷对应从姿态 i 到 i+1 的步末采样，单位为体重倍数。
    脚心移动包含足部滚动，不能等同于接触点滑动。
    """
    root = np.asarray(root_xy, dtype=float)
    foot = np.asarray(feet_xy, dtype=float)
    axis = np.asarray(direction, dtype=float)
    contact = np.asarray(stance)
    load = np.asarray(loads, dtype=float)
    if (root.ndim != 2 or root.shape[1] != 2 or len(root) < 2
            or foot.shape != (len(root), 2, 2) or contact.shape != (len(root), 2)
            or load.shape != (len(root) - 1, 2) or axis.shape != (2,)
            or not all(np.isfinite(a).all() for a in (root, foot, axis, load))
            or np.linalg.norm(axis) < 1.e-9 or (load < 0.).any()
            or not np.isin(contact, [0, 1]).all() or not contact.any(axis=1).all()):
        raise ValueError("需要有效的平面轨迹、非零路线、双脚支撑标注和逐步载荷")
    axis = axis / np.linalg.norm(axis)
    share = np.where(load >= .1, load, 0.)
    total = share.sum(axis=1, keepdims=True)
    share /= np.maximum(total, .1)
    planned = contact[1:] / contact[1:].sum(axis=1, keepdims=True)
    motion = np.diff(root, axis=0) @ axis
    centers = np.diff(foot, axis=0) @ axis
    sweep = motion[:, None] - centers
    return dict(forward=float(motion.sum()), planned=float((sweep * planned).sum()),
                loaded=float((sweep * share).sum()), center=float((centers * share).sum()),
                unloaded=float(motion[total[:, 0] == 0.].sum()))


def landing_speeds(stance, com_velocity, direction, *, offset=5, radius=2, margin=16):
    """沿固定路线比较参考落脚前后两段质心速度，保留所有有完整上下文的事件。"""
    st = np.asarray(stance)
    vel = np.asarray(com_velocity, dtype=float)
    axis = np.asarray(direction, dtype=float)
    if (st.ndim != 2 or st.shape[1] != 2 or not np.isin(st, [0, 1]).all()
            or not st.any(axis=1).all() or vel.shape != st.shape or not np.isfinite(vel).all()
            or axis.shape != (2,) or not np.isfinite(axis).all() or np.linalg.norm(axis) < 1.e-9
            or any(type(v) is not int for v in (offset, radius, margin))
            or not 0 <= radius < offset or margin < offset + radius):
        raise ValueError("请检查支撑标注、质心速度、路线方向和落脚统计窗口")
    speed = vel @ (axis / np.linalg.norm(axis))
    support = st.astype(bool)
    tick, side = np.where(support[1:] & ~support[:-1])
    tick += 1
    keep = (tick >= margin) & (tick < len(st) - margin)
    tick, side = tick[keep], side[keep]
    window = tick[:, None] + np.arange(-radius, radius + 1)
    before = speed[window - offset].mean(axis=1)
    after = speed[window + offset].mean(axis=1)
    return tick, side, before, after


def travel_components(root, feet, heading, loads, direction, *, threshold=.05):
    """把路线方向上的躯干位移拆成五项，单位为米。仅用于诊断，不改变原评分。

    loads 为每一步双脚的法向力与整机重量之比。低载荷步单独记账。
    脚部测点的世界位移包括足底滚动，不能当作接触面的纯滑移。
    """
    root, feet, heading, loads, direction = (np.asarray(a, dtype=float) for a in
                                             (root, feet, heading, loads, direction))
    if (root.ndim != 2 or root.shape[1] != 2 or len(root) < 2
            or heading.shape != root.shape or feet.shape != (len(root), 2, 2)
            or loads.shape != (len(root) - 1, 2) or direction.shape != (2,)
            or not all(np.isfinite(a).all() for a in (root, feet, heading, loads, direction))
            or np.any(loads < 0.) or not np.isfinite(threshold) or threshold <= 0.
            or np.linalg.norm(direction) < 1.e-9 or np.any(np.linalg.norm(heading, axis=1) < 1.e-9)):
        raise ValueError("需要非零朝向、路线方向以及按步对齐的双脚位置和非负载荷")
    axis = direction / np.linalg.norm(direction)
    forward = heading / np.linalg.norm(heading, axis=1, keepdims=True)
    basis = np.stack((forward, np.column_stack((-forward[:, 1], forward[:, 0]))), axis=1)
    relative = np.einsum("tij,tkj->tik", feet - root[:, None], basis)
    total = loads.sum(axis=1, keepdims=True)
    weights = np.divide(loads, total, out=np.zeros_like(loads), where=total >= threshold)
    # 离散乘积差等于两项各自的差分乘以另一项的端点均值，转身时也严格成立。
    mid_basis = .5 * (basis[1:] + basis[:-1])
    mid_relative = .5 * (relative[1:] + relative[:-1])
    sweep = -np.einsum("ti,tik,tk->k", weights, np.diff(relative, axis=0), mid_basis @ axis)
    yaw = -np.einsum("ti,tik,tk->", weights, mid_relative, np.diff(basis, axis=0) @ axis)
    foot = np.sum(weights * (np.diff(feet, axis=0) @ axis))
    free = (np.diff(root, axis=0) @ axis)[total[:, 0] < threshold].sum()
    return dict(along_m=float((root[-1] - root[0]) @ axis), fore_aft_m=float(sweep[0]),
                lateral_m=float(sweep[1]), rotation_m=float(yaw), foot_motion_m=float(foot),
                low_load_m=float(free))
