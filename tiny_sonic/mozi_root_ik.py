"""Preserve the planned support soles when changing the pelvis path."""
import mujoco as mj
import numpy as np

from .mozi_walk_reference import LEG_JOINTS


def fit_support_joints(scene, clip, root_shift):
    model = scene.model
    data = mj.MjData(model)
    joint_names = [f"{side}_{joint}" for side in ("right", "left") for joint in LEG_JOINTS]
    joints = [model.joint(name).id for name in joint_names]
    qids, dofs = model.jnt_qposadr[joints], model.jnt_dofadr[joints]
    columns = [int(np.flatnonzero(scene.qids == index)[0]) for index in qids]
    lower, upper = model.jnt_range[joints].T
    linear = np.zeros((3, model.nv))
    angular = np.zeros((3, model.nv))
    corrections = np.zeros((len(clip.qpos), len(scene.qids)))
    frames = np.flatnonzero(np.linalg.norm(root_shift, axis=1) > .002)
    before, after = [], []
    usable = 0

    for tick in frames:
        pose = clip.qpos[tick]
        sites = np.asarray(scene.sites)[clip.stance[tick]]
        data.qpos[:] = pose
        mj.mj_kinematics(model, data)
        position = data.site_xpos[sites].copy()
        orientation = data.site_xmat[sites].reshape(-1, 3, 3).copy()
        data.qpos[:2] += root_shift[tick]
        initial = pose[qids]
        minimum = np.maximum(lower, initial - .22)
        maximum = np.minimum(upper, initial + .22)
        for _ in range(5):
            mj.mj_kinematics(model, data)
            mj.mj_comPos(model, data)
            jacobian, residual = [], []
            for i, site in enumerate(sites):
                mj.mj_jacSite(model, data, linear, angular, site)
                frame = data.site_xmat[site].reshape(3, 3)
                turn = .5 * np.cross(frame.T, orientation[i].T).sum(axis=0)
                jacobian.extend((linear[:, dofs], .065 * angular[:, dofs]))
                residual.extend((position[i] - data.site_xpos[site], .065 * turn))
            jac = np.concatenate(jacobian)
            error = np.concatenate(residual)
            delta = jac.T @ np.linalg.solve(jac @ jac.T + .0016 * np.eye(len(jac)), error)
            current = data.qpos[qids]
            data.qpos[qids] = np.clip(current + np.clip(delta, -.085, .085), minimum, maximum)
        mj.mj_kinematics(model, data)
        fit_error = np.linalg.norm(data.site_xpos[sites] - position, axis=1)
        original_error = np.linalg.norm(root_shift[tick])
        if fit_error.max() <= .60 * original_error:
            corrections[tick, columns] = data.qpos[qids] - initial
            usable += 1
        before.extend([original_error] * len(sites))
        after.extend(fit_error)

    summary = dict(frames=int(len(frames)), usable_frames=usable, support_samples=len(after))
    if after:
        summary.update(uncorrected_p95_m=float(np.quantile(before, .95)), fitted_p95_m=float(np.quantile(after, .95)))
    return corrections, summary
