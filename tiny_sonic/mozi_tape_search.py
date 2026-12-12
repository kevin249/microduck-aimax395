"""Check whether bounded servo trajectories can satisfy the unchanged MOZI gates."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

import mujoco as mj
from mujoco.rollout import Rollout
import numpy as np
from scipy.ndimage import gaussian_filter1d
import torch

from .mozi_grounded_start import _reset_grounded, _score, startup_reference
from .mozi_mocap_train import (JOINT_COUNT, LIMIT, LOCAL_LAYOUT, LOCAL_OBS, Agent, LocalEpisode,
                               _planar_velocity, load_clips, prepare_local_commands)
from .mozi_predictive_walk import (FULL, FEET, Lookahead, _heading, _planar, _projection_root_correction,
                                  _scene, _sensor, _up)
from .mozi_tracking_study import GATES, choose_windows
from .upstream import pinned


class Search:
    def __init__(self, scene, body, original, case, seed):
        self.scene, self.model = scene, scene.model
        self.case, self.rng = case, np.random.default_rng(seed)
        self.start, self.stop = case["start"], case["stop"]
        self.length = self.stop - self.start
        self.substeps = scene.substeps
        self.body = body
        self.data = mj.MjData(scene.model)
        self.state = np.empty(mj.mj_stateSize(scene.model, FULL))
        mj.mj_getState(scene.model, body.data, self.state, FULL)
        self.warm = body.data.qacc_warmstart.copy()
        self.engine = Rollout(nthread=0)
        self.qgoal = original.qpos[self.start + 1:self.stop + 1]
        self.up = original.up[self.start + 1:self.stop + 1]
        self.command = original.local_command[self.start + 1:self.stop + 1]
        self.baseline = body.clip.qpos[self.start + 1:self.stop + 1, scene.qids]
        self.v = 1 + scene.model.nq
        self.feet = np.stack([_sensor(scene.model, f"predict_{name}") for name in FEET])
        self.active = np.flatnonzero([
            any(part in scene.model.actuator(i).name for part in ("hip", "knee", "ankle", "shoulder"))
            for i in range(scene.model.nu)])
        self.yaw_ids = np.array([scene.model.actuator(f"{side}_hip_yaw").id for side in ("right", "left")])
        self.qvelocity = original.qvel[self.start + 1:self.stop + 1]
        self.stance = original.stance[self.start:self.stop]
        self.speed_gate, self.yaw_gate = GATES["speed_m_s"], GATES["yaw_rad_s"]
        if case["phase"] == "walk":
            requested_speed = np.linalg.norm(self.command[:, 19:21], axis=1).mean()
            self.speed_gate = min(self.speed_gate, max(.045, GATES["relative_walk_speed"] * requested_speed))
        if case["phase"] == "turn":
            requested_yaw = np.abs(self.command[:, 21]).mean()
            self.yaw_gate = min(self.yaw_gate, max(.22, GATES["relative_turn_yaw"] * requested_yaw))

    def close(self):
        self.engine.close()

    def clamp(self, controls):
        targets = np.clip(controls, self.baseline - LIMIT, self.baseline + LIMIT)
        return np.clip(targets, self.scene.lower, self.scene.upper)

    def roll(self, tapes, initial=None):
        state0, warm0 = (self.state, self.warm) if initial is None else initial
        state, sense = self.engine.rollout(
            self.model, self.data, np.repeat(state0[None], len(tapes), axis=0),
            np.ascontiguousarray(np.repeat(tapes, self.substeps, axis=1)),
            initial_warmstart=np.repeat(warm0[None], len(tapes), axis=0),
        )
        return state[:, self.substeps - 1::self.substeps], sense[:, self.substeps - 1::self.substeps]

    def _motion_errors(self, rs):
        up, heading = _up(rs[..., 4:8]), _heading(rs[..., 4:8])
        v = _planar(rs[..., self.v:self.v + 3], heading)
        rate = (rs[..., self.v + 3:self.v + 6] * up).sum(axis=-1)
        speed = np.linalg.norm(v - self.command[:, 19:21], axis=-1)
        yaw = np.abs(rate - self.command[:, 21])
        return speed, yaw

    def _prefix_state(self, tape, count):
        data = mj.MjData(self.model)
        self._set_start(data)
        for step in range(count):
            data.ctrl[:] = tape[step]
            mj.mj_step(self.model, data, nstep=self.substeps)
        state = np.empty_like(self.state)
        mj.mj_getState(self.model, data, state, FULL)
        return state, data.qacc_warmstart.copy()

    def _segment_features(self, states, nominal, first, end, primary=None):
        up, forward = _up(states[..., 4:8]), _heading(states[..., 4:8])
        velocity = states[..., self.v:self.v + 3]
        rate = (states[..., self.v + 3:self.v + 6] * up).sum(axis=-1)
        command = self.command[first:end]
        speed = (_planar(velocity, forward) - command[:, 19:21]) / self.speed_gate
        yaw = (rate - command[:, 21]) / self.yaw_gate
        if primary is not None:
            speed_irls = np.sqrt(primary[0] / (.55 + np.linalg.norm(speed[0], axis=1)))
            yaw_irls = np.sqrt(primary[1] / (.55 + np.abs(yaw[0])))
            speed = speed * speed_irls[None, :, None]
            yaw = yaw * yaw_irls[None, :]
        route = (states[..., 1:4] - self.qgoal[first:end, :3]) / .12
        tilt = (up - self.up[first:end]) * 2.
        tracking = np.concatenate([speed, yaw[..., None], .85 * route, tilt], axis=-1)
        # Match the end state so an improvement inside a segment can join the
        # existing future contact sequence without a velocity or pose jump.
        end_error = states[:, -1] - nominal[end - 1]
        terminal = np.column_stack([
            end_error[:, 1:4] / .045, (up[:, -1] - _up(nominal[end - 1, 4:8])) * 4.5,
            (forward[:, -1] - _heading(nominal[end - 1, 4:8])) * 2.5,
            end_error[:, 1 + self.scene.qids] / .25,
            end_error[:, self.v:self.v + 3] / .28, end_error[:, self.v + 3:self.v + 6] / 2.5,
        ])
        terminal_weight = .58 if primary is not None else 1.
        return np.column_stack([tracking.reshape(len(states), -1) / np.sqrt(end - first),
                                terminal_weight * terminal])

    def _segment_proposals(self, tape, nominal, first, end, width, pulses, primary=None):
        base = tape[first:end]
        amplitude = .020 if pulses else .035
        phase = np.linspace(0., np.pi, end - first)
        axes = np.eye(self.model.nu)[self.active, None, :]
        basis = np.sin(phase)[:, None] * axes
        if pulses:
            # The second mode reverses through the segment, allowing a brief
            # correction without permanently shifting the next contact.
            basis = np.concatenate([basis, np.sin(2. * phase)[:, None] * axes])

        def clamp(values):
            bounded = np.clip(values, self.baseline[first:end] - LIMIT, self.baseline[first:end] + LIMIT)
            return np.clip(bounded, self.scene.lower, self.scene.upper)

        probes = np.concatenate([base[None], clamp(base + amplitude * basis), clamp(base - amplitude * basis)])
        states, _ = self.roll(probes, initial=self._prefix_state(tape, first))
        features = self._segment_features(states, nominal, first, end, primary=primary)
        count = len(basis)
        response = (features[1:count + 1] - features[count + 1:]) / (2 * amplitude)
        stable = np.isfinite(response).all(axis=1)
        J = response[stable].T
        residual = features[0]
        if not np.isfinite(residual).all():
            return base[None]
        hessian = J.T @ J + 4. * np.eye(J.shape[1])
        coefficients = np.linalg.solve(hessian, -(J.T @ residual))
        delta = np.clip(np.einsum("d,dta->ta", coefficients, basis[stable]), -width, width)
        local = np.argsort(np.linalg.norm(features, axis=1))[:4]
        damped = clamp(base + np.array([.25, .55, 1.])[:, None, None] * delta)
        return np.concatenate([probes[local], damped])

    def optimize_blocks(self, tape, rounds, pulses=False, focus_gate=False):
        state, sensors = self.roll(tape[None])
        initial = best_cost = float(self._cost(tape[None], state, sensors, True)[0])
        best = tape
        for index in range(rounds):
            primary = None
            if focus_gate:
                speed, yaw = self._motion_errors(state)
                normalized = np.array([speed.mean() / self.speed_gate, yaw.mean() / self.yaw_gate])
                primary = np.where(normalized > 1., 2.2, .38)
                primary += 1.5 * np.maximum(normalized - 1., 0.)
            size = ((9, 14, 22) if pulses else (18, 28, 42))[index % 3]
            centers = np.arange(size // 2, self.length + size // 4, max(1, size // 2))
            if index % 2:
                speed, yaw = self._motion_errors(state)
                weights = (1., 1.) if primary is None else primary
                error = gaussian_filter1d(weights[0] * speed[0] / self.speed_gate
                                          + weights[1] * yaw[0] / self.yaw_gate,
                                          1.75 if pulses else 5.)
                if pulses:
                    error += np.maximum(error - gaussian_filter1d(error, 5.), 0.)
                weights = error[centers.clip(max=self.length - 1)] + .3
                center = self.rng.choice(centers, p=weights / weights.sum())
            else:
                center = centers[-1 - ((index // 2) % len(centers))]
            first = int(np.clip(center - size // 2, 0, self.length - size))
            end = first + size
            width = .14 if index < rounds // 2 else .075
            if pulses:
                width *= .60
            proposals = self._segment_proposals(best, state[0], first, end, width, pulses, primary)
            trials = np.broadcast_to(best, (len(proposals), *best.shape)).copy()
            trials[:, first:end] = proposals
            rs, ss = self.roll(trials)
            costs = self._cost(trials, rs, ss, True)
            winner = int(np.argmin(costs))
            if costs[winner] < best_cost:
                best, best_cost, state = trials[winner], float(costs[winner]), rs[winner:winner + 1]
        return best, initial, best_cost

    def optimize_gate_sweep(self, tape, rounds):
        """Test several separated edits together against the full-window gates."""
        state, sensors = self.roll(tape[None])
        initial = best_cost = float(self._cost(tape[None], state, sensors, True, gate_sweep=True)[0])
        best = tape
        for iteration in range(rounds):
            speed, yaw = self._motion_errors(state)
            rates = np.array([speed[0] / self.speed_gate, yaw[0] / self.yaw_gate])
            normalized = rates.mean(axis=1)
            priority = np.where(normalized > .98, 1.8 + 2. * (normalized - .98), .35)
            excess = priority @ rates
            size = (12, 19, 27)[iteration % 3]
            offset = (iteration // 3 % 2) * (size // 2)
            starts = np.arange(offset, self.length - size + 1, size)
            weights = np.array([.3 + np.mean(excess[first:first + size]) for first in starts])
            firsts = self.rng.choice(starts, size=min(4, len(starts)), replace=False, p=weights / weights.sum())
            proposals = []
            width = .095 if iteration < rounds * .6 else .065
            for first in sorted(map(int, firsts)):
                end = first + size
                values = self._segment_proposals(best, state[0], first, end, width, pulses=True, primary=priority)
                proposals.append((first, end, values))

            count = sum(len(values) for _, _, values in proposals)
            edits = np.broadcast_to(best, (count, *best.shape)).copy()
            cursor = 0
            for first, end, values in proposals:
                edits[cursor:cursor + len(values), first:end] = values
                cursor += len(values)
            rs, ss = self.roll(edits)
            costs = self._cost(edits, rs, ss, True, gate_sweep=True)
            # Independently viable edits can have useful interactions. Always replay
            # their composition from the original start before accepting it.
            combined = best.copy()
            cursor = 0
            accepted = 0
            for first, end, values in proposals:
                winner = cursor + int(np.argmin(costs[cursor:cursor + len(values)]))
                cursor += len(values)
                if costs[winner] < best_cost:
                    combined[first:end] = edits[winner, first:end]
                    accepted += 1
            winner = int(np.argmin(costs))
            if costs[winner] < best_cost:
                best, best_cost, state = edits[winner], float(costs[winner]), rs[winner:winner + 1]
            if accepted >= 2:
                candidate = np.stack([combined, .5 * (combined + best)])
                rs, ss = self.roll(candidate)
                costs = self._cost(candidate, rs, ss, True, gate_sweep=True)
                winner = int(np.argmin(costs))
                if costs[winner] < best_cost:
                    best, best_cost, state = candidate[winner], float(costs[winner]), rs[winner:winner + 1]
        return best, initial, best_cost

    def optimize_velocity_response(self, tape, rounds):
        """Estimate a servo edit's response through the following support phase."""
        state, sensors = self.roll(tape[None])
        initial = best_cost = float(self._cost(tape[None], state, sensors, True, gate_sweep=True)[0])
        best = tape
        axes = np.eye(self.model.nu)[self.active]
        scales = np.array([self.speed_gate, self.speed_gate, self.yaw_gate])
        for iteration in range(rounds):
            speed, yaw = self._motion_errors(state)
            normalized = np.array([speed[0] / self.speed_gate, yaw[0] / self.yaw_gate])
            severity = normalized.mean(axis=1)
            emphasis = .55 + 2.4 * np.maximum(severity - .92, 0.)
            length = (10, 17, 24)[iteration % 3]
            starts = np.arange(0, self.length - length + 1, 4)
            priority = gaussian_filter1d(emphasis @ normalized, 5.)[starts + length // 2]
            # Keep some coverage near the beginning of the window, where an edit
            # can avoid several subsequent compensating moves.
            first = int(self.rng.choice(starts, p=(priority + .5) / (priority + .5).sum()))
            end = first + length
            prefix = self._prefix_state(best, first)
            tail = best[first:]
            phase = np.linspace(0., np.pi, length)
            shape = np.stack([np.sin(phase), np.sin(2. * phase)])
            basis = (shape[:, None, :, None] * axes[None, :, None, :]).reshape(-1, length, self.model.nu)
            amplitude = .026 if iteration % 2 == 0 else .046

            def bound_patch(value):
                reference = self.baseline[first:end]
                return np.clip(np.clip(value, reference - LIMIT, reference + LIMIT), self.scene.lower, self.scene.upper)

            probes = np.concatenate([tail[None, :length], bound_patch(tail[:length] + amplitude * basis),
                                     bound_patch(tail[:length] - amplitude * basis)])

            def replay(patches):
                suffix = np.broadcast_to(tail, (len(patches), *tail.shape)).copy()
                suffix[:, :length] = patches
                rs, ss = self.roll(suffix, initial=prefix)
                prefix_rs = np.broadcast_to(state[:, :first], (len(suffix), first, state.shape[-1]))
                prefix_ss = np.broadcast_to(sensors[:, :first], (len(suffix), first, sensors.shape[-1]))
                return np.concatenate([prefix_rs, rs], axis=1), np.concatenate([prefix_ss, ss], axis=1)

            rs, ss = replay(probes)
            prediction_end = min(self.length, end + 14)
            prediction = rs[:, first:prediction_end]
            rotation = prediction[..., 4:8]
            up, heading = _up(rotation), _heading(rotation)
            velocity = prediction[..., self.v:self.v + 6]
            angular = (velocity[..., 3:] * up).sum(axis=-1)
            actual = np.concatenate([_planar(velocity[..., :3], heading), angular[..., None]], axis=-1)
            reference = self.command[first:prediction_end, 19:22]
            error = (actual - reference) / scales
            # Approximate the mean absolute rate error. Weight the achieved motion
            # at the next exchange as well as inside the edited interval.
            planar = np.linalg.norm(error[0, :, :2], axis=-1)
            weights = np.sqrt(np.c_[np.repeat((emphasis[0] / (.35 + planar))[:, None], 2, axis=1),
                                    emphasis[1] / (.35 + np.abs(error[0, :, 2]))])
            pose = prediction[..., 1:4] - self.qgoal[first:prediction_end, :3]
            balance = np.concatenate([pose * [3., 3., 10.], (up - self.up[first:prediction_end]) * 2.], axis=-1)
            features = np.concatenate([error * weights, balance], axis=-1).reshape(len(probes), -1)
            count = len(basis)
            derivative = (features[1:count + 1] - features[count + 1:]) / (2 * amplitude)
            usable = np.isfinite(derivative).all(axis=1)
            if not np.isfinite(features[0]).all():
                continue
            jac = derivative[usable].T / np.sqrt(prediction_end - first)
            residual = features[0] / np.sqrt(prediction_end - first)
            coefficient = np.linalg.solve(jac.T @ jac + 3.0 * np.eye(jac.shape[1]), -(jac.T @ residual))
            delta = np.clip(np.einsum("d,dtu->tu", coefficient, basis[usable]), -.16, .16)
            correction = bound_patch(tail[:length] + np.array([.25, .55, 1.])[:, None, None] * delta)
            extra_rs, extra_ss = replay(correction)
            patches = np.concatenate([probes, correction])
            rs, ss = np.concatenate([rs, extra_rs]), np.concatenate([ss, extra_ss])
            variants = np.broadcast_to(best, (len(patches), *best.shape)).copy()
            variants[:, first:end] = patches
            scores = self._cost(variants, rs, ss, True, gate_sweep=True)
            winner = int(np.argmin(scores))
            if scores[winner] < best_cost:
                best, best_cost = variants[winner], float(scores[winner])
                state, sensors = rs[winner:winner + 1], ss[winner:winner + 1]
        return best, initial, best_cost

    def optimize_contact_phase(self, tape, rounds):
        """Advance or delay existing joint commands around a support exchange."""
        time = np.arange(self.length)
        edge = np.minimum(time, time[::-1])
        names = [self.model.actuator(i).name for i in range(self.model.nu)]
        right = np.array([n.startswith("right_") and "shoulder" not in n for n in names])
        left = np.array([n.startswith("left_") and "shoulder" not in n for n in names])
        # Include a synchronized change and changes to either leg independently.
        modes = np.stack([right | left, right, left])
        consecutive = np.any(self.stance[1:] != self.stance[:-1], axis=1)
        switches = np.flatnonzero(consecutive) + 1
        switches = switches[(switches >= 6) & (switches < self.length - 6)]
        if not len(switches):
            switches = time[10:-10:15]
        initial_rs, ss = self.roll(tape[None])
        initial = best_score = float(self._cost(tape[None], initial_rs, ss, True, gate_sweep=True)[0])
        best, state = tape, initial_rs
        for i in range(rounds):
            if i == 0:
                shape = np.minimum(edge / 9., 1.)[None]
            else:
                speed, yaw = self._motion_errors(state)
                severity = gaussian_filter1d(speed[0] / self.speed_gate + yaw[0] / self.yaw_gate, 6.)
                weights = .35 + severity[switches]
                centers = self.rng.choice(switches, min(3, len(switches)), replace=False, p=weights / weights.sum())
                width = (9, 14, 19)[i % 3]
                phase = np.minimum(np.abs(time[None] - centers[:, None]) / width, 1.)
                shape = .5 * (1. + np.cos(np.pi * phase)) * np.minimum(edge / 5., 1.)
            shifts = np.array([-3., -1.6, -.7, .7, 1.6, 3.])
            sample = time + (shifts[:, None, None] * shape[None]).reshape(-1, self.length)
            lo = np.floor(sample).astype(int).clip(0, self.length - 1)
            hi = np.minimum(lo + 1, self.length - 1)
            weight = (sample - lo)[..., None]
            warped = best[lo] * (1. - weight) + best[hi] * weight
            variants = np.where(modes[:, None, None, :], warped[None], best[None, None])
            trials = self.clamp(variants.reshape(-1, *best.shape))
            rs, ss = self.roll(trials)
            scores = self._cost(trials, rs, ss, True, gate_sweep=True)
            winner = int(np.argmin(scores))
            if scores[winner] < best_score:
                best, best_score, state = trials[winner], float(scores[winner]), rs[winner:winner + 1]
        return best, initial, best_score

    def optimize_damped(self, tape, rounds):
        state, sensors = self.roll(tape[None])
        initial = cost = float(self._cost(tape[None], state, sensors, True)[0])
        best = tape
        joints = [self.model.actuator(i).name for i in range(self.model.nu)]
        groups = [np.array([i for i, name in enumerate(joints) if name.endswith(suffix)])
                  for suffix in ("yaw", "roll", "pitch")]
        groups.append(self.active)
        times = np.arange(self.length)
        for i in range(rounds):
            group = groups[i % len(groups)]
            if not len(group):
                continue
            speed, yaw = self._motion_errors(state)
            error = gaussian_filter1d(speed[0] / .12 + yaw[0] / .65, 4.)
            if i < len(groups):
                # Check whole-window shaping first, then only modify segments.
                envelope = np.ones(self.length)
            else:
                width = (8., 15., 31.)[(i // len(groups)) % 3]
                probability = np.maximum(error, .2)
                center = self.rng.choice(self.length, p=probability / probability.sum())
                envelope = np.exp(-.5 * ((times - center) / width)**2)
            command = best[:, group]
            velocity = state[0][:, self.v + self.scene.dids[group]]
            # Shape the servo request and add velocity-opposing corrections.
            # All gains act only on the commands and leave the model unchanged.
            widths = (.65, 1.15, 1.8)
            smooth = [gaussian_filter1d(command, width, axis=0) - command for width in widths]
            momentum = velocity - gaussian_filter1d(velocity, 2.5, axis=0)
            damping = [-np.clip(gain * momentum, -.09, .09) for gain in (.003, .007, .013)]
            earlier = np.vstack([command[1:], command[-1:]]) - command
            later = np.vstack([command[:1], command[:-1]]) - command
            changes = [
                *smooth,
                *damping,
                .55 * smooth[1] + damping[0],
                .60 * smooth[1] + damping[1],
                .50 * earlier,
                .50 * later,
                smooth[0] + .35 * earlier,
                smooth[0] + .35 * later,
            ]
            trials = np.broadcast_to(best, (len(changes), *best.shape)).copy()
            trials[:, :, group] += envelope[None, :, None] * np.stack(changes)
            trials = self.clamp(trials)
            rs, ss = self.roll(trials)
            scores = self._cost(trials, rs, ss, True)
            winner = int(np.argmin(scores))
            if scores[winner] < cost:
                best, cost, state = trials[winner], float(scores[winner]), rs[winner:winner + 1]
        return best, initial, cost

    def optimize_torque(self, tape, rounds):
        state, sensors = self.roll(tape[None])
        initial = cost = float(self._cost(tape[None], state, sensors, True)[0])
        best = tape
        model = self.model
        gear = model.actuator_gear[:, 0]
        gain = model.actuator_gainprm[:, 0]
        bias = model.actuator_biasprm[:, :3]
        lower, upper = model.actuator_forcerange.T
        time = np.arange(self.length)
        for i in range(rounds):
            position = state[0][:, 1 + self.scene.qids] * gear
            velocity = state[0][:, self.v + self.scene.dids] * gear
            demand = gain * best + bias[:, 0] + bias[:, 1] * position + bias[:, 2] * velocity
            overshoot = np.abs(demand - np.clip(demand, lower, upper))
            activity = gaussian_filter1d(overshoot.mean(axis=1), 2.) + .01
            center = self.rng.choice(self.length, p=activity / activity.sum())
            width = (5., 9., 17., 30.)[i % 4]
            envelope = (np.ones(self.length) if i < 3
                        else np.exp(-.5 * ((time - center) / width)**2))[:, None]
            changes = []
            for headroom in (.99, .90, .80):
                allowed = np.clip(demand, headroom * lower, headroom * upper)
                displacement = np.clip((allowed - demand) / gain, -.12, .12)
                displacement = gaussian_filter1d(displacement, .75, axis=0) * envelope
                changes += [.35 * displacement, .70 * displacement, displacement]
            trials = self.clamp(best + np.stack(changes))
            rs, ss = self.roll(trials)
            scores = self._cost(trials, rs, ss, True)
            winner = int(np.argmin(scores))
            if scores[winner] < cost:
                best, cost, state = trials[winner], float(scores[winner]), rs[winner:winner + 1]
        return best, initial, cost

    def _cost(self, tapes, rs, ss, margin, gate_sweep=False):
        root, quat = rs[..., 1:4], rs[..., 4:8]
        vel = rs[..., self.v:self.v + 3]
        up = _up(quat)
        local_speed, yaw = self._motion_errors(rs)
        foot_pos = ss[..., self.feet]
        offset = foot_pos - root[..., None, :]
        # Invert the predicted root quaternion to measure feet in its full local frame.
        axis = quat[..., None, 1:]
        crossed = 2. * np.cross(axis, offset)
        local_feet = offset - quat[..., None, :1] * crossed + np.cross(axis, crossed)
        foot_error = np.linalg.norm(local_feet - self.command[:, 25:31].reshape(-1, 2, 3), axis=-1).mean(axis=-1)
        route = np.linalg.norm(root - self.qgoal[:, :3], axis=-1)
        joint = np.mean((rs[..., 1 + self.scene.qids] - self.qgoal[:, self.scene.qids]) ** 2, axis=-1)
        averaged = np.stack([local_speed.mean(1) / self.speed_gate, yaw.mean(1) / self.yaw_gate,
                             foot_error.mean(1) / GATES["feet_m"], route.mean(1) / GATES["route_mean_m"],
                             np.sqrt(joint.mean(1)) / GATES["joint_rad"]], axis=1)
        score = np.mean(averaged, axis=1) + .55 * np.maximum(averaged - 1., 0.).mean(axis=1)
        if self.case["stop_interval"] is not None:
            a, b = self.case["stop_interval"]
            stop_vel = np.linalg.norm(vel[:, a-self.start-1:b-self.start-1, :2], axis=-1).mean(axis=1)
            stop_ratio = stop_vel / GATES["stop_speed_m_s"]
            score += .23 * stop_ratio
            if margin:
                averaged = np.column_stack([averaged, stop_ratio])
        down = (root[..., 2] < np.maximum(.09, self.qgoal[:, 2] - .08)) | (up[..., 2] < .51)
        risk = (.18 * np.maximum(.74 - up[..., 2], 0.) + 1.5 * np.maximum(.14 - root[..., 2], 0.)).mean(axis=1)
        delta = np.mean(np.diff(tapes, axis=1) ** 2, axis=(1, 2))
        score += (30. * down.any(axis=1) + 15. * down.mean(axis=1) + 4. * risk
                  + 5. * (route > .30).mean(axis=1) + .08 * delta)
        if margin:
            violation = np.maximum(averaged - 1., 0.)
            score += 2.0 * violation.max(axis=1) + violation.sum(axis=1)
            if gate_sweep:
                score += 5. * violation.max(axis=1) + 2. * violation.sum(axis=1)
        return np.where(np.isfinite(score), score, np.inf)

    def cost(self, tapes, margin=False):
        return self._cost(tapes, *self.roll(tapes), margin)

    def optimize_margin(self, tape, rounds):
        rs, ss = self.roll(tape[None])
        initial = best_cost = float(self._cost(tape[None], rs, ss, True)[0])
        best = tape
        spans = np.array([4., 7., 12., 20.])
        time = np.arange(self.length)
        side = np.array([[self.model.actuator(f"{leg}_{joint}").id
                          for joint in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle_pitch", "ankle_roll")]
                         for leg in ("right", "left")])
        for i in range(rounds):
            speed, yaw = self._motion_errors(rs)
            error = gaussian_filter1d(speed[0] / .12 + yaw[0] / .65, 4.)
            probability = np.maximum(error, .3)
            probability /= probability.sum()
            width = spans[i % len(spans)]
            # Regularly cover the whole horizon instead of focusing only on
            # the largest rate spikes. Include both magnitudes and signs.
            centers = np.r_[self.rng.choice(self.length, 8, p=probability),
                            self.rng.integers(0, self.length, 8)]
            envelope = np.exp(-.5 * ((time[None] - centers[:, None]) / width)**2)
            shape = np.zeros((len(centers), self.model.nu))
            amplitude = .10 if i < rounds // 2 else .055
            for j, values in enumerate(shape):
                leg = j % 2
                ids = side[leg] if j < 8 else side.ravel()
                values[ids] = self.rng.normal(0., amplitude, len(ids))
                if j < 4:
                    values.fill(0.)
                    values[self.yaw_ids] = self.rng.normal(0., amplitude, len(self.yaw_ids))
            delta = envelope[..., None] * shape[:, None, :]
            trials = self.clamp(np.concatenate([best[None] + delta, best[None] - delta]))
            state, sensors = self.roll(trials)
            cost = self._cost(trials, state, sensors, True)
            idx = int(np.argmin(cost))
            if cost[idx] < best_cost:
                best, best_cost = trials[idx], float(cost[idx])
                rs = state[idx:idx + 1]
        return best, initial, best_cost

    def optimize(self, tape, rounds):
        variants = [tape] + [self.clamp(gaussian_filter1d(tape, w, axis=0)) for w in (1., 2., 3.5)]
        costs = self.cost(np.stack(variants))
        which = int(np.argmin(costs))
        best, best_cost = variants[which], float(costs[which])
        initial = float(costs[0])
        time = np.arange(self.length)
        for i in range(rounds):
            # Perturb a smooth section of the tape, then rerun the full physical
            # horizon. An apparent short-lived gain cannot hide a later fall.
            trials = np.broadcast_to(best, (12, *best.shape)).copy()
            location = np.linspace(6, self.length - 8, 11).astype(int)
            location += self.rng.integers(-7, 8, size=11)
            for j, center in enumerate(location, 1):
                width = self.rng.choice((3., 6., 11., 20.))
                envelope = np.exp(-.5 * ((time - center)/width)**2)
                dims = self.yaw_ids if j % 4 == 0 else self.active
                scale = .09 if i < rounds // 2 else .045
                change = self.rng.normal(0., scale, len(dims))
                trials[j][:, dims] += envelope[:, None] * change
            trials = self.clamp(trials)
            verdict = self.cost(trials)
            idx = int(np.argmin(verdict))
            if verdict[idx] < best_cost:
                best, best_cost = trials[idx], float(verdict[idx])
        return best, initial, best_cost

    def _set_start(self, data):
        mj.mj_resetData(self.model, data)
        mj.mj_setState(self.model, data, self.state, FULL)
        data.qacc_warmstart[:] = self.warm

    def _difference(self, out, q1, v1, q2, v2):
        # Free-root rotation lives on SO(3); use MuJoCo tangent coordinates
        # for both dynamics and tracking differences.
        n = self.model.nv
        mj.mj_differentiatePos(self.model, out[:n], 1., q1, q2)
        out[n:2*n] = v2 - v1

    def _linearize(self, tape):
        model = self.model
        n, u = 2 * model.nv, model.nu
        data = mj.MjData(model)
        self._set_start(data)
        A, B = np.empty((self.length, n, n)), np.empty((self.length, n, u))
        sub_a, sub_b = np.empty((n, n)), np.empty((n, u))
        q, v = [data.qpos.copy()], [data.qvel.copy()]
        for i, control in enumerate(tape):
            data.ctrl[:] = control
            aa, bb = np.eye(n), np.zeros((n, u))
            for _ in range(self.substeps):
                mj.mjd_transitionFD(model, data, 2e-5, False, sub_a, sub_b, None, None)
                aa, bb = sub_a @ aa, sub_a @ bb + sub_b
                mj.mj_step(model, data)
            A[i], B[i] = aa, bb
            q.append(data.qpos.copy())
            v.append(data.qvel.copy())
        return A, B, np.asarray(q), np.asarray(v)

    def _rate_model(self, q, v, tick):
        nv = self.model.nv
        n = 2 * nv
        diagonal = np.r_[36., 36., 145., 3., 3., 1.2, np.full(nv - 6, .18),
                         .0, .0, .8, .22, .22, .0, np.full(nv - 6, .014)]
        cost = np.diag(diagonal)
        tangent = np.zeros(n)
        self._difference(tangent, self.qgoal[tick], self.qvelocity[tick], q, v)
        gradient = diagonal * tangent
        gates = np.array([self.speed_gate, self.speed_gate, self.yaw_gate])

        def local_rate(quaternion):
            return np.r_[_planar(v[:3], _heading(quaternion)), _up(quaternion) @ v[3:6]]

        actual = local_rate(q[3:7])
        residual = (actual - self.command[tick, 19:22]) / gates
        jac = np.zeros((3, n))
        forward = _heading(q[3:7])
        jac[:2, nv:nv + 2] = [forward, [-forward[1], forward[0]]]
        jac[2, nv + 3:nv + 6] = _up(q[3:7])
        position_delta = np.zeros(nv)
        epsilon = 1e-5
        for axis in range(3, 6):
            position_delta[axis] = 1.
            turned = q.copy()
            mj.mj_integratePos(self.model, turned, position_delta, epsilon)
            jac[:, axis] = (local_rate(turned[3:7]) - actual) / epsilon
            position_delta[axis] = 0.
        jac /= gates[:, None]
        # Approximate the absolute-error objective while limiting the
        # influence of individual impact samples on the linear solve.
        speed = np.linalg.norm(residual[:2])
        weight = np.array([1.65 / (.40 + speed), 1.65 / (.40 + speed),
                           1.20 / (.40 + abs(residual[2]))])
        cost += jac.T @ (weight[:, None] * jac)
        gradient += jac.T @ (weight * residual)
        return cost, gradient

    def _model_step(self, tape, damping, rate=False):
        model = self.model
        A, B, q, v = self._linearize(tape)
        n, u = 2 * model.nv, model.nu
        Q = np.diag(np.r_[22., 22., 90., 2., 2., .8, np.full(model.nv - 6, .12),
                          7., 7., .60, .20, .20, .75, np.full(model.nv - 6, .006)])
        error = np.zeros((self.length + 1, n))
        for t in range(1, self.length + 1):
            self._difference(error[t], self.qgoal[t - 1], self.qvelocity[t - 1], q[t], v[t])
        if rate:
            terms = [(Q, np.zeros(n))]
            terms.extend(self._rate_model(q[t], v[t], t - 1) for t in range(1, self.length + 1))
        else:
            terms = [(Q, Q @ e) for e in error]
        terminal, terminal_gradient = terms[-1]
        S, g = 2. * terminal, 2. * terminal_gradient
        feed = np.zeros((self.length, u))
        gain = np.zeros((self.length, u, n))
        for t in reversed(range(self.length)):
            a, b = A[t], B[t]
            h = b.T @ S @ b + damping * np.eye(u)
            cross = b.T @ S @ a
            rhs = np.column_stack([b.T @ g, cross])
            solved = np.linalg.solve(h, rhs)
            feed[t], gain[t] = -solved[:, 0], -solved[:, 1:]
            local_cost, local_gradient = terms[t]
            g = local_gradient + a.T @ g - cross.T @ solved[:, 0]
            S = local_cost + a.T @ S @ a - cross.T @ solved[:, 1:]
            S = .5 * (S + S.T)
        return feed, gain, q, v

    def _feedback_tape(self, tape, feed, gain, q, v, fraction, feedback_scale=1.):
        model = self.model
        data = mj.MjData(model)
        self._set_start(data)
        result = np.empty_like(tape)
        error = np.empty(2 * model.nv)
        for t in range(self.length):
            self._difference(error, q[t], v[t], data.qpos, data.qvel)
            delta = np.clip(fraction * feed[t] + feedback_scale * (gain[t] @ error), -.25, .25)
            control = np.clip(tape[t] + delta, self.baseline[t] - LIMIT, self.baseline[t] + LIMIT)
            result[t] = np.clip(control, self.scene.lower, self.scene.upper)
            data.ctrl[:] = result[t]
            mj.mj_step(model, data, nstep=self.substeps)
        return result

    def optimize_linear(self, tape, rounds):
        initial = best_cost = float(self.cost(tape[None])[0])
        best = tape
        damping = .25
        for _ in range(rounds):
            feed, gain, q, v = self._model_step(best, damping)
            if not all(np.isfinite(x).all() for x in (feed, gain, q, v)):
                damping *= 4.
                continue
            variants = [self._feedback_tape(best, feed, gain, q, v, frac) for frac in (.8, .4, .2, .08)]
            costs = self.cost(np.stack(variants))
            idx = int(np.argmin(costs))
            if costs[idx] < best_cost:
                best, best_cost = variants[idx], float(costs[idx])
                damping = max(.04, damping * .5)
            else:
                damping *= 3.
        return best, initial, best_cost

    def optimize_rate_linear(self, tape, rounds):
        initial = cost = float(self.cost(tape[None], margin=True)[0])
        best = tape
        damping = 1.5
        for _ in range(rounds):
            feed, gain, q, v = self._model_step(best, damping, rate=True)
            if not all(np.isfinite(x).all() for x in (feed, gain, q, v)):
                damping *= 4.
                continue
            variants = [self._feedback_tape(best, feed, gain, q, v, fraction, scale)
                        for scale in (0., .40, 1.) for fraction in (.08, .22, .45)]
            scores = self.cost(np.stack(variants), margin=True)
            winner = int(np.argmin(scores))
            if scores[winner] < cost:
                best, cost = variants[winner], float(scores[winner])
                damping = max(.10, damping * .65)
            else:
                damping *= 2.5
        return best, initial, cost

    def optimize_stabilized(self, tape, rounds):
        state, sensors = self.roll(tape[None])
        initial = cost = float(self._cost(tape[None], state, sensors, True)[0])
        best = tape
        model = self.model
        time = np.arange(self.length)
        feet_and_legs = np.array([
            model.actuator(f"{leg}_{joint}").id for leg in ("right", "left")
            for joint in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle_pitch", "ankle_roll")])
        first_q, first_v = self.state[1:1 + model.nq], self.state[self.v:self.v + model.nv]
        for i in range(rounds):
            if i % 10 == 0:
                feed, gain, _, _ = self._model_step(best, 2.4, rate=True)
                if not np.isfinite(gain).all():
                    gain = np.zeros_like(gain)
                if not np.isfinite(feed).all():
                    feed = np.zeros_like(feed)
            q = np.vstack([first_q, state[0, :, 1:1 + model.nq]])
            v = np.vstack([first_v, state[0, :, self.v:self.v + model.nv]])
            speed, yaw = self._motion_errors(state)
            severity = gaussian_filter1d(speed[0] / self.speed_gate + yaw[0] / self.yaw_gate, 3.)
            probability = np.maximum(severity, .25)
            probability /= probability.sum()
            width = (2.5, 5., 9.)[i % 3]
            amplitude = .043 if i < rounds // 2 else .024
            candidates = []
            # Compare physical corrections to the archived state in addition
            # to open-loop changes. Keep the rate gains modest near impacts.
            for scale in (0., .30, .65):
                candidates.append(self._feedback_tape(best, feed, gain, q, v, .08, scale))
            for trial in range(6):
                centers = self.rng.choice(self.length, 2, replace=False, p=probability)
                envelope = np.exp(-.5 * ((time[None] - centers[:, None]) / width)**2)
                change = np.zeros((2, model.nu))
                axes = self.yaw_ids if trial % 3 == 0 else feet_and_legs
                change[:, axes] = self.rng.normal(0., amplitude, (2, len(axes)))
                perturbation = envelope.T @ change
                for sign in (-1., 1.):
                    candidates.append(self._feedback_tape(
                        best, sign * perturbation, gain, q, v, 1., .35 if trial % 2 else .65))
            trials = np.stack(candidates)
            rs, ss = self.roll(trials)
            scores = self._cost(trials, rs, ss, True)
            winner = int(np.argmin(scores))
            if scores[winner] < cost:
                best, cost, state = trials[winner], float(scores[winner]), rs[winner:winner + 1]
        return best, initial, cost

    def _force_delta(self, q, v, a, displacement, velocity_offset, acceleration_offset):
        model, scene = self.model, self.scene
        data = mj.MjData(model)
        delta = np.zeros((len(q), model.nu))
        gear = model.actuator_gear[:, 0]
        for i in range(len(q)):
            data.qpos[:] = q[i]
            data.qvel[:] = v[i]
            data.qacc[:] = a[i]
            mj.mj_inverse(model, data)
            prior = data.qfrc_inverse.copy()
            mj.mj_integratePos(model, data.qpos, displacement[i], 1.)
            data.qvel[:] = v[i] + velocity_offset[i]
            data.qacc[:] = a[i] + acceleration_offset[i]
            mj.mj_inverse(model, data)
            change = data.qfrc_inverse - prior
            # Large changes in inferred root wrench indicate that the pose
            # correction would demand additional support from the floor.
            limit = 1. + np.linalg.norm(change[:3]) / 10. + np.linalg.norm(change[3:6]) / 3.
            delta[i] = np.clip(change[scene.dids] / (gear * limit), -.8, .8)
        return delta

    def _stance_ik(self, q, displacement):
        scene, model = self.scene, self.model
        data = mj.MjData(model)
        jac = np.zeros((3, model.nv))
        angular = np.zeros((3, model.nv))
        legs = [[scene.dids[j] for j in self.active
                 if model.actuator(j).name.startswith(prefix) and "shoulder" not in model.actuator(j).name]
                for prefix in ("right_", "left_")]
        for i, (pose, offset) in enumerate(zip(q, displacement, strict=True)):
            data.qpos[:] = pose
            mj.mj_kinematics(model, data)
            mj.mj_comPos(model, data)
            heights = data.site_xpos[scene.sites, 2]
            for side, (site, leg) in enumerate(zip(scene.sites, legs, strict=True)):
                if not self.stance[i, side] or heights[side] - heights.min() > .030:
                    continue
                mj.mj_jacSite(model, data, jac, angular, site)
                block = jac[:, leg]
                foot_shift = jac[:, :6] @ offset[:6]
                angles = -block.T @ np.linalg.solve(block @ block.T + .0016 * np.eye(3), foot_shift)
                offset[leg] = np.clip(angles, -.12, .12)

    def optimize_inverse(self, tape, rounds):
        model, scene = self.model, self.scene
        state, sensors = self.roll(tape[None])
        initial = cost = float(self._cost(tape[None], state, sensors, True)[0])
        best = tape
        dt = self.substeps * model.opt.timestep
        ramp = np.clip(np.minimum(np.arange(self.length), np.arange(self.length)[::-1]) / 5., 0., 1.)
        gain = model.actuator_gainprm[:, 0]
        damping = -model.actuator_biasprm[:, 2]
        for i in range(rounds):
            q = np.vstack([self.state[1:1 + model.nq], state[0, :-1, 1:1 + model.nq]])
            v = np.vstack([self.state[self.v:self.v + model.nv], state[0, :-1, self.v:self.v + model.nv]])
            a = np.gradient(v, dt, axis=0)
            impulse = gaussian_filter1d(v[:, :6], (1.1, 2.0, 3.2)[i % 3], axis=0) - v[:, :6]
            impulse[:, 2] = 0.
            vertical = _up(q[:, 3:7])
            impulse[:, 3:6] = (impulse[:, 3:6] * vertical).sum(axis=1, keepdims=True) * vertical
            impulse *= ramp[:, None]
            movement = np.cumsum(impulse, axis=0) * dt
            movement -= np.linspace(0., 1., len(movement))[:, None] * movement[-1]
            proposals = []
            for mix in (.10, .20, .36):
                adjustment = np.zeros_like(v)
                adjustment[:, :6] = mix * movement
                self._stance_ik(q, adjustment)
                adjustment = gaussian_filter1d(adjustment, .70, axis=0) * ramp[:, None]
                dv = np.gradient(adjustment, dt, axis=0)
                da = np.gradient(dv, dt, axis=0)
                torque = self._force_delta(q, v, a, adjustment, dv, da)
                shift = adjustment[:, scene.dids] + damping / gain * dv[:, scene.dids]
                for force_gain in (.38, .72, 1.):
                    proposals.append(best + np.clip(shift + force_gain * torque / gain, -.15, .15))
            trials = self.clamp(np.stack(proposals))
            rs, ss = self.roll(trials)
            scores = self._cost(trials, rs, ss, True)
            winner = int(np.argmin(scores))
            if scores[winner] < cost:
                best, cost, state = trials[winner], float(scores[winner]), rs[winner:winner + 1]
        return best, initial, cost


_worker = None


def _init(upstream, clips, state, rounds, strategy, profiles, capture_threads, root_corrections):
    global _worker
    actor = Agent(LOCAL_OBS).eval()
    actor.load_state_dict(state)
    _worker = (_scene(upstream), {c.name: c for c in clips}, actor, rounds, strategy, profiles, capture_threads,
               root_corrections)


def _capture(scene, actor, original, case, profile, threads, root_correction=None):
    nominal = Lookahead(scene, actor, seed=42, profile=profile, rollout_threads=threads,
                        intent_clip=original if profile == "rate-intent" else None, root_correction=root_correction)
    tape = []

    def collect(b, obs):
        action = nominal(b, obs)
        tape.append(np.clip(b.clip.qpos[b.tick + 1, scene.qids] + action, scene.lower, scene.upper))
        return action

    try:
        result, poses = _score(scene, actor, original, case, True, True, action_fn=collect)
    finally:
        nominal.close()
    return result, poses, np.asarray(tape)


def _rank(result):
    rates = [result["local_speed_mae"] / result["speed_gate_m_s"],
             result["yaw_rate_mae"] / result["yaw_gate_rad_s"],
             result["feet_mae_m"] / GATES["feet_m"], result["joint_rmse_rad"] / GATES["joint_rad"],
             result["route_mae_m"] / GATES["route_mean_m"]]
    if result["stop_speed_m_s"] is not None:
        rates.append(result["stop_speed_m_s"] / GATES["stop_speed_m_s"])
    misses = np.maximum(np.asarray(rates) - 1., 0.)
    if result["first_drift_s"] is not None:
        misses[4] += 1.
    return (result["no_fall"], result["local_pass"] and result["route_pass"],
            result["route_pass"], -float(misses.max()), -float(misses.sum()),
            result["first_fall_s"] if result["first_fall_s"] is not None else result["seconds"])


class ServoFeedbackEpisode(LocalEpisode):
    """在物理子步中用关节速度修正舵机目标。"""

    def __init__(self, scene, damping, lateral_only):
        super().__init__(scene)
        names = [scene.model.actuator(i).name for i in range(scene.model.nu)]
        suffixes = ("hip_yaw", "hip_roll", "ankle_roll") if lateral_only else (
            "hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle_pitch", "ankle_roll")
        self.damping = damping * np.array([name.endswith(suffixes) for name in names])

    def _step_physics(self):
        scene, data = self.scene, self.data
        target = data.ctrl.copy()
        reference = self.clip.qpos[self.tick, scene.qids]
        velocity = np.clip(self.clip.qvel[self.tick, scene.dids], -8., 8.)
        lower = np.maximum(reference - LIMIT, scene.lower)
        upper = np.minimum(reference + LIMIT, scene.upper)
        for _ in range(scene.substeps):
            correction = np.clip(self.damping * (velocity - data.qvel[scene.dids]), -.09, .09)
            data.ctrl[:] = np.clip(target + correction, lower, upper)
            mj.mj_step(scene.model, data)


def _play(scene, actor, original, case, tape, observer=None, episode_cls=LocalEpisode):
    start = case["start"]
    fixed = startup_reference(scene, original, start)
    ref = fixed.qpos[start + 1:case["stop"] + 1, scene.qids]
    lower = np.maximum(ref - LIMIT, scene.lower)
    upper = np.minimum(ref + LIMIT, scene.upper)
    if (tape.shape != ref.shape or not np.isfinite(tape).all()
            or np.any(tape < lower - 1e-6) or np.any(tape > upper + 1e-6)):
        raise ValueError("servo targets do not match reference bounds")

    def replay(body, _observation):
        return tape[body.tick - start] - body.clip.qpos[body.tick + 1, scene.qids]

    return _score(scene, actor, original, case, True, True, action_fn=replay, on_step=observer,
                  episode_cls=episode_cls)


@torch.inference_mode()
def _archived_trial(case, baseline, optimized, motion_trace=False):
    scene, clips, actor, *_ = _worker
    original = clips[case["clip"]]
    before, base_poses = _play(scene, actor, original, case, baseline)
    trace = []
    weight = scene.model.body_mass.sum() * abs(scene.model.opt.gravity[2])
    torque_limit = np.max(np.abs(scene.model.actuator_forcerange), axis=1)

    def record_motion(body, loads):
        data = body.data
        frame = data.xmat[scene.trunk].reshape(3, 3)
        expected = original.local_command[body.tick, JOINT_COUNT:JOINT_COUNT + 3]
        actual = np.r_[_planar_velocity(frame, data.qvel[:3]), frame[2] @ data.qvel[3:6]]
        capped = np.count_nonzero(np.abs(data.actuator_force) >= .995 * torque_limit)
        trace.append(np.r_[expected, actual, loads / weight, capped])

    after, poses = _play(scene, actor, original, case, optimized, record_motion if motion_trace else None)
    return dict(**case, before=before, after=after), (
        original.qpos[case["start"]:case["stop"] + 1], base_poses, poses), (baseline, optimized), trace


@torch.inference_mode()
def _feedback_trial(case, baseline, optimized):
    scene, clips, actor, *_ = _worker
    original = clips[case["clip"]]
    before, poses = _play(scene, actor, original, case, optimized)
    zero = partial(ServoFeedbackEpisode, damping=0., lateral_only=False)
    _, zero_poses = _play(scene, actor, original, case, optimized, episode_cls=zero)
    if not np.allclose(poses, zero_poses, rtol=0., atol=1e-7):
        raise RuntimeError("zero feedback did not reproduce the archived trajectory")
    trials = []
    after, selected = before, poses
    chosen = None
    for gain, lateral_only in ((.0035, False), (.007, False), (.012, False), (.007, True), (.014, True)):
        episode = partial(ServoFeedbackEpisode, damping=gain, lateral_only=lateral_only)
        result, trace = _play(scene, actor, original, case, optimized, episode_cls=episode)
        config = dict(gain_s=gain, lateral_only=lateral_only)
        trials.append(dict(config=config, result=result))
        if _rank(result) > _rank(after):
            after, selected, chosen = result, trace, config
    return dict(**case, before=before, after=after, chosen=chosen, trials=trials), (
        original.qpos[case["start"]:case["stop"] + 1], poses, selected), (baseline, optimized), []


@torch.inference_mode()
def _trial(case, archive=None):
    scene, clips, actor, rounds, strategy, profiles, capture_threads, root_corrections = _worker
    original = clips[case["clip"]]
    start = case["start"]
    fixed = startup_reference(scene, original, start)
    body = LocalEpisode(scene)
    _reset_grounded(body, fixed, start)
    if archive is None:
        before, poses, baseline = _capture(scene, actor, original, case, profiles[0], capture_threads)
        tape = baseline
        initial, initial_poses, source = before, poses, profiles[0]
        alternatives = profiles[1:]
    else:
        baseline, tape = archive
        before, poses = _play(scene, actor, original, case, baseline)
        initial, initial_poses = _play(scene, actor, original, case, tape)
        source = "archive"
        alternatives = profiles
    for profile in alternatives:
        if initial["local_pass"] and initial["route_pass"]:
            break
        correction = root_corrections.get(original.name)
        result, trace, alternative = _capture(scene, actor, original, case, profile, capture_threads, correction)
        if len(alternative) == case["stop"] - start and _rank(result) > _rank(initial):
            source = f"{profile}-projection-filter" if correction is not None else profile
            initial, initial_poses, tape = result, trace, alternative
    if len(tape) != case["stop"] - start:
        raise RuntimeError("no nominal controller produced a full control tape")
    search = Search(scene, body, original, case, 42)
    try:
        raw, _ = search.roll(tape[None])
        agreement = float(np.max(np.abs(raw[0, :, 1:4] - initial_poses[1:, :3])))
        # Refuse to select an offline sequence when the simulator and replay do
        # not even reproduce the original controller's root path.
        if agreement > .003:
            raise RuntimeError(f"batched tape and stepped simulation disagree by {agreement:g} m")
        optimizers = {"linear": search.optimize_linear, "sample": search.optimize, "margin": search.optimize_margin,
                      "blocks": search.optimize_blocks, "damped": search.optimize_damped,
                      "pulses": partial(search.optimize_blocks, pulses=True), "rate-linear": search.optimize_rate_linear,
                      "torque": search.optimize_torque, "stabilized": search.optimize_stabilized,
                      "inverse": search.optimize_inverse,
                      "active-gate": partial(search.optimize_blocks, pulses=True, focus_gate=True),
                      "gate-sweep": search.optimize_gate_sweep, "velocity-response": search.optimize_velocity_response,
                      "contact-phase": search.optimize_contact_phase}
        exact_fallback = strategy not in ("sample", "linear") or archive is not None
        if initial["local_pass"] and initial["route_pass"] and exact_fallback:
            improved = tape
            objective_before = objective_after = float(search.cost(tape[None], margin=True)[0])
        else:
            improved, objective_before, objective_after = optimizers[strategy](tape, rounds)
    finally:
        search.close()

    after, trace = _play(scene, actor, original, case, improved)
    kept_optimization = not np.array_equal(improved, tape)
    if exact_fallback and _rank(after) < _rank(initial):
        after, trace = initial, initial_poses
        improved = tape
        objective_after = objective_before
        kept_optimization = False
    return dict(**case, before=before, initial=initial, after=after, predicted_nominal_agreement_m=agreement,
                objective_before=objective_before, objective_after=objective_after,
                nominal_source=source, kept_optimization=kept_optimization), (
                    original.qpos[start:case["stop"] + 1], poses, trace), (baseline, improved), []


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_refs", type=Path)
    parser.add_argument("holdout_refs", type=Path)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--rounds", type=int, default=24)
    parser.add_argument("--strategy", choices=("sample", "linear", "margin", "blocks", "damped", "pulses",
                                               "rate-linear", "torque", "stabilized", "inverse", "active-gate",
                                               "gate-sweep", "velocity-response", "contact-phase"),
                        default="sample")
    parser.add_argument("--profiles", nargs="+",
                        choices=("balance", "anchored", "rate-refine", "rate-propulsion", "rate-ready",
                                 "rate-carry", "rate-ensemble", "rate-intent"),
                        help="predictive starts, or additional candidates when refining an archive")
    parser.add_argument("--capture-threads", type=int, default=0,
                        help="native simulation threads per predictive start")
    parser.add_argument("--before-projection-refs", type=Path,
                        help="capture additional predictive starts with the stance projection impulses filtered")
    parser.add_argument("--evidence", type=Path)
    archived = parser.add_mutually_exclusive_group()
    archived.add_argument("--replay", type=Path, help="verify an archived set of servo targets")
    archived.add_argument("--refine-archive", type=Path, help="start from archived, physically verified targets")
    archived.add_argument("--servo-feedback", type=Path, help="test rate feedback on an archived trajectory")
    parser.add_argument("--motion-trace", type=Path, help="save physical velocity and foot load during archived replay")
    parser.add_argument("--development", action="store_true")
    args = parser.parse_args()
    if args.rounds < 0 or args.workers < 1 or args.capture_threads < 0:
        parser.error("rounds and thread counts must be nonnegative and workers must be positive")
    archive_path = args.replay or args.refine_archive or args.servo_feedback
    profiles = args.profiles or ([] if archive_path is not None else ["balance"])
    if archive_path is not None and args.development:
        parser.error("the archive uses only the full frozen window set")
    if args.motion_trace is not None and args.replay is None:
        parser.error("motion trace requires archived replay")
    if args.before_projection_refs is not None and (args.refine_archive is None or not profiles
                                                    or any(p not in ("rate-carry", "rate-intent") for p in profiles)):
        parser.error("before-projection references require archive refinement with rate-carry or rate-intent starts")
    train_clips, training = load_clips(args.train_refs, 9)
    clips, holdout = load_clips(args.holdout_refs, 3)
    raw = args.manifest.read_bytes()
    manifest = json.loads(raw)
    ckpt = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
    if (manifest["train_digest"], manifest["holdout_digest"], manifest["gates"],
            ckpt["clips_sha256"], ckpt["layout"]) != (training, holdout, GATES, training, LOCAL_LAYOUT):
        raise ValueError("training checkpoint or evaluation contract differs from the frozen study")
    if args.development:
        nominal = [w for clip in train_clips for w in choose_windows(clip)]
        windows = [next(w for w in nominal if w["phase"] == phase) for phase in ("walk", "stop", "turn")]
        clips = train_clips
    else:
        windows = manifest["windows"]
    names = [f'{w["clip"]} {w["start"] / 50.:.2f}s' for w in windows]
    needed = {w["clip"] for w in windows}
    clips = [c for c in clips if c.name in needed]
    root_corrections, projection_sources = {}, {}
    if args.before_projection_refs is not None:
        for clip in clips:
            filename = f"{clip.name}.npz"
            root_corrections[clip.name], projection_sources[clip.name] = _projection_root_correction(
                clip, args.before_projection_refs / filename, args.holdout_refs / filename)
    upstream = pinned("mozi_rl", args.upstream)
    prepare_local_commands(upstream, clips)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init,
                             initargs=(upstream, clips, ckpt["agent"], args.rounds, args.strategy,
                                       profiles, args.capture_threads, root_corrections)) as pool:
        results = [None] * len(windows)
        arrays, events, controls, motion = {}, {}, {}, {}
        if archive_path is None:
            jobs = {pool.submit(_trial, window): i for i, window in enumerate(windows)}
        else:
            with np.load(archive_path, allow_pickle=False) as archive:
                expected = {f"{name}_{label}" for name in names for label in ("baseline", "policy")}
                expected.add("manifest_sha256")
                if (set(archive.files) != expected
                        or archive["manifest_sha256"].item() != sha256(raw).hexdigest()):
                    raise ValueError("archived servo targets do not match the frozen window set")
                pairs = [(archive[f"{name}_baseline"], archive[f"{name}_policy"]) for name in names]
            if args.replay is not None:
                jobs = {pool.submit(_archived_trial, window, *pair, args.motion_trace is not None): i
                        for i, (window, pair) in enumerate(zip(windows, pairs, strict=True))}
            elif args.servo_feedback is not None:
                jobs = {pool.submit(_feedback_trial, window, *pair): i
                        for i, (window, pair) in enumerate(zip(windows, pairs, strict=True))}
            else:
                jobs = {pool.submit(_trial, window, pair): i
                        for i, (window, pair) in enumerate(zip(windows, pairs, strict=True))}
        for job in as_completed(jobs):
            row, traces, targets, trace = job.result()
            results[jobs[job]] = row
            print(row["clip"], row["phase"], [row[k]["no_fall"] for k in ("before", "after")],
                  [row[k]["local_pass"] for k in ("before", "after")],
                  [round(row[k]["yaw_rate_mae"], 3) for k in ("before", "after")], flush=True)
            name = names[jobs[job]]
            if trace:
                motion[name] = np.asarray(trace)
            if args.evidence is not None:
                for label, trace in zip(("reference", "baseline", "policy"), traces, strict=True):
                    arrays[f"{name}_{label}"] = trace
                for label, tape in zip(("baseline", "policy"), targets, strict=True):
                    controls[f"{name}_{label}"] = tape
                events[name] = {
                    label: dict(first_fall_s=row[key]["first_fall_s"],
                                first=[row[key]["first_drift_s"], "tracking_loss"]
                                if row[key]["first_drift_s"] is not None else None)
                    for label, key in (("baseline", "before"), ("policy", "after"))
                }
    method = "replay" if args.replay is not None else (
        "servo-feedback" if args.servo_feedback is not None else args.strategy)
    rounds = 0 if args.replay is not None or args.servo_feedback is not None else args.rounds
    report = dict(manifest_sha256=sha256(raw).hexdigest(), split="development" if args.development else "holdout",
                  rounds=rounds, strategy=method, profiles=profiles, windows=results)
    if projection_sources:
        report["before_projection_sha256"] = projection_sources
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.evidence is not None:
        args.evidence.mkdir(parents=True, exist_ok=True)
        events = {name: events[name] for name in names}
        np.savez_compressed(args.evidence / "review-traces.npz", **arrays)
        if args.servo_feedback is None:
            np.savez_compressed(args.evidence / "servo-targets.npz",
                                manifest_sha256=sha256(raw).hexdigest(), **controls)
        (args.evidence / "review-events.json").write_text(json.dumps(events, indent=2) + "\n", encoding="utf-8")
    if args.motion_trace is not None:
        columns = ("reference_forward_m_s", "reference_lateral_m_s", "reference_yaw_rad_s",
                   "actual_forward_m_s", "actual_lateral_m_s", "actual_yaw_rad_s",
                   "right_normal_load_bw", "left_normal_load_bw", "actuators_at_torque_limit")
        np.savez_compressed(args.motion_trace, columns=columns, **motion)


if __name__ == "__main__":
    main()
