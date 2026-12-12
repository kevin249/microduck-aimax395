"""Save deterministic simulation state for diagnosing the middle of a recording."""
from hashlib import sha256
import json

import mujoco as mj
import numpy as np


STATE = mj.mjtState.mjSTATE_INTEGRATION
CONTROLLER_ARRAYS = ("previous", "last_targets", "pending", "anchors", "anchor_yaw", "anchored",
                     "loaded_streak", "established_support", "unloaded_streak", "route_error",
                     "rate_error", "rate_weights")
CONTROLLER_VALUES = ("next_tick", "recovery_foot", "route_distance_sum", "route_samples")
EPISODE_ARRAYS = ("previous", "previous_feet", "feet_on_floor")
EPISODE_VALUES = ("tick", "contact_streak", "drift_streak")


def reference_digest(clip):
    checksum = sha256(clip.name.encode("utf-8"))
    checksum.update(json.dumps(clip.ground_contact_names).encode("utf-8"))
    for value in (clip.qpos, clip.qvel, clip.up, clip.stance, clip.soft_floor, clip.ground_contacts):
        if value is not None:
            checksum.update(np.ascontiguousarray(value).tobytes())
    return checksum.hexdigest()


def _terrain_digest(scene):
    model = scene.model
    steps = sorted(i for i in scene.support_geoms if model.geom(i).name.startswith("terrain_step_"))
    if not steps:
        return None
    checksum = sha256()
    for component in (model.geom_pos, model.geom_quat, model.geom_size):
        checksum.update(component[steps].tobytes())
    return checksum.hexdigest()


def capture(path, body, obs, controller, original, reference_sha256=None):
    state = np.empty(mj.mj_stateSize(body.scene.model, STATE))
    mj.mj_getState(body.scene.model, body.data, state, STATE)
    arrays = dict(state=state, observation=obs, history=np.stack(body.history))
    scalars = {}
    for prefix, obj, array_names, value_names in (("episode", body, EPISODE_ARRAYS, EPISODE_VALUES),
                                                  ("controller", controller, CONTROLLER_ARRAYS, CONTROLLER_VALUES)):
        scalars[prefix] = {}
        for key in array_names:
            attr = getattr(obj, key)
            if attr is not None:
                arrays[f"{prefix}_{key}"] = attr
        for key in value_names:
            attr = getattr(obj, key)
            scalars[prefix][key] = attr.item() if isinstance(attr, np.generic) else attr
    meta = dict(clip=original.name, reference_sha256=reference_sha256 or reference_digest(original),
                controller_profile=controller.profile, rate=controller.rate, horizon=controller.ticks,
                terrain_sha256=_terrain_digest(body.scene), rng=controller.rng.bit_generator.state, scalars=scalars)
    temporary = path.with_suffix(".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, metadata=json.dumps(meta, allow_nan=False), **arrays)
    temporary.replace(path)


def metadata(path):
    with np.load(path, allow_pickle=False) as data:
        return json.loads(data["metadata"].item())


def restore(path, body, controller, original):
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(data["metadata"].item())
        if (meta["clip"], meta["reference_sha256"], meta["controller_profile"], meta["rate"], meta["horizon"]) != (
                original.name, reference_digest(original), controller.profile, controller.rate, controller.ticks):
            raise ValueError("snapshot clip, scoring reference or controller timing does not match")
        if meta.get("terrain_sha256") != _terrain_digest(body.scene):
            raise ValueError("snapshot terrain differs from the evaluation scene")
        mj.mj_setState(body.scene.model, body.data, data["state"], STATE)
        mj.mj_forward(body.scene.model, body.data)
        mj.mj_setState(body.scene.model, body.data, data["state"], STATE)
        body.history.clear()
        body.history.extend(data["history"])
        for prefix, obj, names in (("episode", body, EPISODE_ARRAYS), ("controller", controller, CONTROLLER_ARRAYS)):
            for key in names:
                field = f"{prefix}_{key}"
                setattr(obj, key, data[field] if field in data else None)
            for key, value in meta["scalars"][prefix].items():
                setattr(obj, key, value)
        controller.rng.bit_generator.state = meta["rng"]
        return data["observation"]
