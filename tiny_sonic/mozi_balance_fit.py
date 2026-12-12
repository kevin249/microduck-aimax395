"""从预测控制示范拟合 Tiny SONIC 的髋踝输出，保持其他关节和编码器不变。"""
import math

import torch

from .mozi_mocap_train import JOINT_COUNT, LIMIT, LOCAL_OBS


def balance_ids(model):
    return [model.actuator(f"{side}_{joint}_{axis}").id
            for side in ("right", "left") for joint in ("hip", "ankle") for axis in ("roll", "pitch")]


@torch.no_grad()
def fit_balance_head(actor, observations, actions, ids, *, penalty, weights=None):
    """在压缩前的残差上做加权岭回归，正则项约束相对原输出层的变化。"""
    if not math.isfinite(penalty) or penalty <= 0.:
        raise ValueError("正则系数必须是正数")
    if len(set(ids)) != 8 or len(ids) != 8 or min(ids) < 0 or max(ids) >= JOINT_COUNT:
        raise ValueError("需要八个独立的髋踝关节")
    n = len(observations)
    if (not n or observations.shape != (n, LOCAL_OBS) or actions.shape != (n, JOINT_COUNT)
            or not observations.isfinite().all() or not actions.isfinite().all()
            or actions.abs().max() > LIMIT + 1e-6):
        raise ValueError("示范尺寸或幅值错误")
    if weights is None:
        weights = observations.new_ones(n)
    if weights.shape != (n,) or not weights.isfinite().all() or weights.min() < 0. or weights.max() == 0.:
        raise ValueError("样本权重必须非负且至少一个为正")
    prop = actor.prop(observations[:, :actor.prop_dim])
    motion = actor.motion(observations[:, actor.prop_dim:])
    features = actor.decoder[:-1](torch.cat([prop, motion], dim=1))
    head = actor.decoder[-1]
    target = torch.atanh((actions[:, ids] / LIMIT).clamp(-.9999, .9999))
    error = (target - head(features)[:, ids]).double()
    weights = weights.double().reshape(-1, 1)
    weights = weights / weights.sum()
    features = features.double()
    mean = weights.T @ features
    centered = features - mean
    gram = centered.T @ (centered * weights)
    gram.diagonal().add_(penalty)
    delta = torch.linalg.solve(gram, centered.T @ (error * weights))
    bias = weights.T @ error - mean @ delta
    if not torch.isfinite(delta).all() or not torch.isfinite(bias).all():
        raise ValueError("拟合失败，跳过权重更新")
    head.weight[ids] += delta.T.to(head.weight)
    head.bias[ids] += bias.flatten().to(head.bias)
