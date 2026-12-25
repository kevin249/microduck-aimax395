"""从训练片段首次失跟前复位，并保留普通复位。"""

import json
from hashlib import sha256

import numpy as np

from .mozi_mocap_reference import CONTROL_HZ


def load_tracking_loss_bank(path, clips, digest):
    """只允许使用当前训练划分生成的共享失跟帧。"""
    raw = path.read_bytes()
    bank = json.loads(raw)
    frames = bank["failure_ticks"]
    if bank["clips_sha256"] != digest or set(frames) != {clip.name for clip in clips}:
        raise ValueError("共享失跟样本与训练轨迹不一致")
    ticks = tuple(tuple(frames[clip.name]) for clip in clips)
    if not any(ticks) or any(
        type(t) is not int or not 1 <= t < len(clip.qpos)
        for clip, row in zip(clips, ticks, strict=True) for t in row
    ):
        raise ValueError("共享失跟样本为空或含有无效帧")
    return ticks, sha256(raw).hexdigest()


class TrackingLossSampler:
    def __init__(self, clips, count, bank=None):
        self.lengths = [len(clip.qpos) for clip in clips]
        self.bank = bank
        self.visits = [np.zeros((n + CONTROL_HZ - 1) // CONTROL_HZ, dtype=int) for n in self.lengths]
        self.failures = [np.zeros_like(row) for row in self.visits]
        self.failure_ticks = [np.zeros_like(row) for row in self.visits]
        self.last_bucket = np.full(count, -1, dtype=int)
        self.failed = np.zeros(count, dtype=bool)
        self.prioritized_restarts = 0

    def start(self, env_id, clip_id, default, rng):
        self.failed[env_id] = False
        self.last_bucket[env_id] = -1
        if self.bank is not None:
            candidates = self.bank[clip_id]
            if not candidates or rng.random() >= .35:
                return default
            tick = rng.choice(candidates)
        else:
            failures = self.failures[clip_id]
            weights = failures / np.maximum(self.visits[clip_id], 4)
            if not weights.any() or rng.random() >= .35:
                return default
            bucket = rng.choice(len(weights), p=weights / weights.sum())
            tick = self.failure_ticks[clip_id][bucket] // failures[bucket]
        self.prioritized_restarts += 1
        return int(np.clip(tick - rng.integers(12, 31), 0, max(0, self.lengths[clip_id] - 45)))

    def observe(self, env_id, clip_id, tick, drift_streak):
        if self.failed[env_id]:
            return
        bucket = tick // CONTROL_HZ
        if bucket != self.last_bucket[env_id]:
            self.visits[clip_id][bucket] += 1
            self.last_bucket[env_id] = bucket
        if drift_streak >= 10:
            self.failures[clip_id][bucket] += 1
            self.failure_ticks[clip_id][bucket] += tick
            self.failed[env_id] = True

    def summary(self):
        return dict(first_tracking_losses=sum(int(row.sum()) for row in self.failures),
                    failure_buckets=sum(int(np.count_nonzero(row)) for row in self.failures),
                    tracking_loss_restarts=self.prioritized_restarts)
