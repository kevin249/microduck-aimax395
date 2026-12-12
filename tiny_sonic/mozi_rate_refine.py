"""以物理预演的局部响应修正平面速度和偏航。"""
import numpy as np


def refine_rate(targets, actuators, clamp, evaluate, committed_ticks, propulsion=False, rate_weights=None,
                pulse_contacts=None, absolute_fit=False, prefer_immediate_rates=False):
    """保留原动作作候选，使用短时对称扰动生成速度反馈修正。"""
    ticks = len(targets)
    phase = np.linspace(0., 1., ticks)
    # Separate the initial correction from the remainder of the prediction.
    early = np.maximum(1. - phase * 1.7, 0.)
    late = np.minimum(phase * 1.7, 1.)
    profiles = [early, late]
    if pulse_contacts is not None:
        tick = np.arange(ticks)
        exchanges = np.flatnonzero(np.any(pulse_contacts[1:] != pulse_contacts[:-1], axis=-1))
        # Include the applied commands and the transfer separately so a
        # brief push-off or braking action need not persist for half a step.
        profiles.append(np.exp(-.5 * ((tick - (committed_ticks - 1) * .5) / 1.25)**2))
        if len(exchanges) and exchanges[0] >= committed_ticks:
            profiles.append(np.exp(-.5 * ((tick - exchanges[0]) / 1.65)**2))
    unit = np.eye(targets.shape[-1])[actuators]
    basis = np.stack(profiles)[:, None, :, None] * unit[None, :, None, :]
    basis = basis.reshape(-1, *targets.shape)
    amplitude = .045
    samples = np.concatenate([
        targets[None], clamp(targets + amplitude * basis), clamp(targets - amplitude * basis),
    ])
    costs, risk, errors = evaluate(samples)
    if not (np.isfinite(errors[0]).all() and np.isfinite(costs[0]) and np.isfinite(risk[0])):
        return targets

    # Include both instantaneous rates and their average over the next action
    # interval. A small rate spike and a persistent bias need different controls.
    weights = np.ones(ticks)
    weights[:committed_ticks] = 1.5
    immediate_ticks = min(ticks, committed_ticks + 2)
    if prefer_immediate_rates:
        weights[:immediate_ticks] += .5 * weights.sum() / immediate_ticks
        weights /= 1.5
    weights_by_axis = np.array([1.35, 1.35, .85]) if propulsion else 1.
    if rate_weights is not None:
        change = np.sqrt(rate_weights / [.65, .35])
        weights_by_axis = weights_by_axis * change[[0, 0, 1]]
    response = errors * weights_by_axis
    weighted = response * np.sqrt(weights[None, :, None])
    average = response[:, :min(ticks, 2 * committed_ticks + 2)].mean(axis=1)
    if absolute_fit:
        # Weight the linearization by the baseline error on both axes. The
        # acceptance score uses a planar norm and absolute yaw error, so
        # an isolated hard-to-reach frame should not dominate the fit.
        planar = np.sum(response[0, :, :2]**2, axis=-1)
        yaw = response[0, :, 2]**2
        weighted *= (1. + np.stack([planar, planar, yaw], axis=-1))**-.25
        average_error = np.array([np.sum(average[0, :2]**2)] * 2 + [average[0, 2]**2])
        average *= (1. + average_error)**-.25
    features = np.column_stack((weighted.reshape(len(errors), -1),
                                1.5 * average)) / np.sqrt(ticks)
    count = len(basis)
    derivative = (features[1:count + 1] - features[count + 1:]) / (2 * amplitude)
    usable = np.isfinite(derivative).all(axis=1)
    jacobian = derivative[usable].T
    matrix = jacobian.T @ jacobian + 2.4 * np.eye(jacobian.shape[1])
    coefficient = np.linalg.solve(matrix, -(jacobian.T @ features[0]))
    delta = np.einsum("j,jta->ta", coefficient, basis[usable])
    delta = np.clip(delta, -.16, .16)
    extra = clamp(targets + np.array([.25, .5, 1.])[:, None, None] * delta)
    extra_cost, extra_risk, extra_err = evaluate(extra)
    samples = np.concatenate([samples, extra])
    costs = np.r_[costs, extra_cost]
    risk = np.r_[risk, extra_risk]
    errors = np.concatenate([errors, extra_err])
    admissible = ((risk <= risk[0] + .014) & (costs <= costs[0] + .055)
                  & np.isfinite(errors).all(axis=(1, 2)))
    # A tracked rate cannot win by drifting or losing the stability margin
    # of the reference prediction over this same short horizon.
    speed = np.linalg.norm(errors[..., :2], axis=-1)
    yaw = np.abs(errors[..., 2])
    speed_weight, yaw_weight = (.65, .35) if rate_weights is None else rate_weights
    rate_error = speed_weight * speed + yaw_weight * yaw
    tracking = rate_error.mean(axis=1)
    if prefer_immediate_rates:
        tracking = (tracking + .5 * rate_error[:, :immediate_ticks].mean(axis=1)) / 1.5
    if propulsion:
        # Once both rates approach their target, avoid spending the remaining
        # motion authority on yaw while planar tracking is still above target.
        excess = np.maximum(speed.mean(axis=1) - .85, 0.)
        tracking += .55 * excess
    objective = tracking + 2.2 * (costs - costs[0])
    ranking = np.where(admissible, objective, np.inf)
    return samples[int(np.argmin(ranking))]
