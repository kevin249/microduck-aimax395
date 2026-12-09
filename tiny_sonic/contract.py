"""The tracking-v1 wire contract, shared by training and CPU inference."""
from dataclasses import dataclass
from pathlib import Path
import json

import numpy as np

LAYOUT = "tracking-v1"
HZ = 50
DT = 1 / HZ
JOINTS = ("left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
          "neck_pitch", "head_pitch", "head_yaw", "head_roll", "right_hip_yaw",
          "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle")
HOME = np.array([0, -.0873, -.4579, -.0049, .4530, .3491, .3491, 0, 0,
                 0, .0873, .4579, .0049, -.4530], dtype=np.float32)
HOME.setflags(write=False)
ACTION_DIM = len(JOINTS)
ACTION_SCALE = 1.0
ACTION_LIMIT = 0.40  # V1, in radians at scale 1; not a hardware safety envelope.
HEAD = JOINTS.index("head_yaw")
HISTORY = 4
PROP = 48
LOOKAHEAD = (1, 3, 6, 12, 20)
REF = 17
OBS = HISTORY * PROP + len(LOOKAHEAD) * REF
MAX_FRAMES = 3000


def vector(value, width):
    out = np.asarray(value, dtype=np.float32)
    if out.shape != (width,) or not np.isfinite(out).all():
        raise ValueError(f"expected {width} finite floats, got {out.shape}")
    return out


@dataclass(frozen=True)
class Clip:
    """Each row is [14 q-home (rad), heading-frame vx/vy (m/s), yaw rate (rad/s)]."""
    frames: np.ndarray

    def __post_init__(self):
        frames = np.array(self.frames, dtype=np.float32, copy=True)
        if (frames.ndim != 2 or frames.shape[1] != REF or
                not 2 <= len(frames) <= MAX_FRAMES or not np.isfinite(frames).all()):
            raise ValueError(f"expected 2..{MAX_FRAMES} finite reference frames of width {REF}")
        if np.any(np.abs(frames[:, :ACTION_DIM]) > ACTION_LIMIT):
            raise ValueError("reference exceeds tracking-v1 joint envelope")
        frames.setflags(write=False)
        object.__setattr__(self, "frames", frames)

    def at(self, cursor):
        if cursor < 0:
            raise ValueError("negative reference cursor")
        row = self.frames[min(cursor, len(self.frames) - 1)].copy()
        if cursor >= len(self.frames) - 1:
            row[ACTION_DIM:] = 0
        return row

    def window(self, cursor):
        return np.concatenate([self.at(cursor + lag) for lag in LOOKAHEAD])

    def save(self, path):
        Path(path).write_text(json.dumps(dict(layout=LAYOUT, hz=HZ, joints=JOINTS,
                                               frames=self.frames.tolist()), allow_nan=False), encoding="utf-8")

    @classmethod
    def load(cls, path):
        with Path(path).open(encoding="utf-8") as file:
            obj = json.load(file)
        if (obj.get("layout"), obj.get("hz"), tuple(obj.get("joints", []))) != (LAYOUT, HZ, JOINTS):
            raise ValueError(f"{path}: incompatible layout, sample rate or joint order")
        return cls(obj["frames"])


class Observation:
    def __init__(self):
        self.reset()

    def reset(self):
        self.history = None
        self.previous = np.zeros(ACTION_DIM, dtype=np.float32)

    def build(self, gyro, gravity, q, qd, clip, cursor):
        frame = np.concatenate((vector(gyro, 3), vector(gravity, 3),
                                vector(q, ACTION_DIM) - HOME, vector(qd, ACTION_DIM), self.previous))
        if self.history is None:
            self.history = np.tile(frame, (HISTORY, 1))
        else:
            self.history[:-1] = self.history[1:]
            self.history[-1] = frame
        return np.concatenate((self.history.ravel(), clip.window(cursor)))

    def accept(self, output):
        self.previous = vector(output, ACTION_DIM).copy()
        return HOME + ACTION_SCALE * np.clip(self.previous, -ACTION_LIMIT, ACTION_LIMIT)