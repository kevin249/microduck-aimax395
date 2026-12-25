"""从因果舵机与 IMU 历史估计右脚、左脚承重概率。"""

from collections import deque
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO
from pathlib import Path

import numpy as np

from .mozi_flex import LEG_JOINTS


CONTACT_MODES = ("truth", "masked", "virtual")
HISTORY_LAGS = (0, 1, 2, 4)
JOINT_NAMES = tuple(f"{side}_{joint}" for side in ("right", "left") for joint in LEG_JOINTS)
JOINT_WIDTH = len(JOINT_NAMES)
PACKET_WIDTH = 4 * JOINT_WIDTH + 6
MODEL_SHAPES = ((PACKET_WIDTH * len(HISTORY_LAGS), 48), (48, 24), (24, 2))


def history_rows(packets):
    indices = np.maximum(np.arange(len(packets))[:, None] - HISTORY_LAGS, 0)
    return packets[indices].reshape(len(packets), -1)


class ServoPacket:
    """按具名关节读取数据。力矩是 BAM 模型值，对接实机需标定负载反馈。"""

    def __init__(self, scene):
        self.legs = np.array([scene.model.actuator(name).id for name in JOINT_NAMES])
        self.qids = scene.qids[self.legs]
        self.dids = scene.dids[self.legs]
        self.imu = np.concatenate([np.arange(3) + scene.model.sensor(name).adr.item()
                                   for name in ("imu_accel", "imu_ang_vel")])

    def __call__(self, body):
        q = body.data.qpos[self.qids]
        dq = body.data.qvel[self.dids]
        torque = body.data.actuator_force[self.legs]
        return np.r_[q, dq, body.target[self.legs] - q, torque, body.data.sensordata[self.imu]].astype(np.float32)


@dataclass(frozen=True)
class ContactModel:
    schema = 1
    digest: str
    center: np.ndarray
    scale: np.ndarray
    layers: tuple

    @classmethod
    def load(cls, path):
        raw = Path(path).read_bytes()
        with np.load(BytesIO(raw), allow_pickle=False) as file:
            if (file["schema"].item() != cls.schema or tuple(file["joint_names"]) != JOINT_NAMES
                    or tuple(file["history_lags"]) != HISTORY_LAGS):
                raise ValueError("虚拟触地模型的格式或输入顺序不匹配")
            center, scale = file["center"], file["scale"]
            layers = tuple((file[f"weight_{i}"], file[f"bias_{i}"]) for i in range(len(MODEL_SHAPES)))
        width = MODEL_SHAPES[0][0]
        if (center.shape != (width,) or scale.shape != center.shape or (scale <= 0).any()
                or any(w.shape != (a, b) or bias.shape != (b,)
                       for (w, bias), (a, b) in zip(layers, MODEL_SHAPES, strict=True))
                or not all(np.isfinite(item).all() for item in (center, scale, *(v for layer in layers for v in layer)))):
            raise ValueError("虚拟触地模型的权重或归一化参数无效")
        return cls(sha256(raw).hexdigest(), center, scale, layers)

    def predict(self, history):
        values = np.clip((history - self.center) / self.scale, -8., 8.)
        for weight, bias in self.layers[:-1]:
            values = np.tanh(values @ weight + bias)
        weight, bias = self.layers[-1]
        return 1. / (1. + np.exp(-np.clip(values @ weight + bias, -30., 30.)))


class LoadModel(ContactModel):
    """预测右、左足竖直载荷，单位为体重，独立回归范围为 0 到 2。"""
    schema = 2

    def predict(self, history):
        return 2. * super().predict(history)


class ContactObserver:
    def __init__(self, scene, model):
        self.packet = ServoPacket(scene)
        self.model = model
        self.history = deque(maxlen=max(HISTORY_LAGS) + 1)
        self.tick = None

    def reset(self):
        self.history.clear()
        self.tick = None

    def predict(self, body):
        if self.tick != body.tick:
            packet = self.packet(body)
            if not self.history:
                self.history.extend([packet] * self.history.maxlen)
            else:
                self.history.append(packet)
            history = np.concatenate([self.history[-1-lag] for lag in HISTORY_LAGS])
            self.probabilities = self.model.predict(history)
            self.tick = body.tick
        return self.probabilities


def check_contact_model(mode, model, actuator, expected_digest=None):
    if mode not in CONTACT_MODES:
        raise ValueError("未知的足底接触观测来源")
    if mode == "virtual" and (model is None or actuator == "position"):
        raise ValueError("虚拟触地需要估计器权重与 BAM 舵机")
    if expected_digest is not None and (model is None or model.digest != expected_digest):
        raise ValueError("虚拟触地估计器与策略检查点不匹配")


def checkpoint_contact_mode(checkpoint, model, actuator):
    settings = checkpoint.get("training_actuator", {})
    mode = settings.get("contact_observation", "truth")
    check_contact_model(mode, model, actuator, settings.get("contact_model_sha256"))
    return mode
