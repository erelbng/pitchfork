"""Apply a Pitchfork ``DRSample`` to a MuJoCo ``mjModel`` (mujoco >= 3).

MuJoCo's native API is single-model, so this writes ONE env's sampled values
into ``model``'s NumPy field arrays. For vectorized rollouts build one
perturbed model per worker (or edit the batched fields under MJX).

This module imports nothing from MuJoCo — it only mutates the array fields of
whatever ``model`` you pass, so it is import-safe and unit-testable without a
MuJoCo install. Resolve the integer ids below from your MJCF, e.g.
``model.geom("ball").id`` / ``model.body("trunk").id``.

Notes / approximations
----------------------
* MuJoCo has no explicit restitution; bounciness is encoded in ``geom_solref``
  (``[timeconst, dampratio]``). We map ``restitution`` → ``dampratio ≈ 1 - e``
  (clamped to ``[0.02, 1]``): lower damping = bouncier.
* ``geom_friction`` is ``[slide, torsion, roll]``; we set slide from the
  friction draw and roll from ``rolling_friction`` for the ball.
* MuJoCo friction is per-geom (combined per contact), so static-vs-dynamic and
  per-pair friction collapse to the geom slide coefficient.
"""

from __future__ import annotations

import numpy as np

from ..sample import DRSample


def _bounce_to_dampratio(e: float) -> float:
    return float(np.clip(1.0 - e, 0.02, 1.0))


def apply_dr(model, dr: DRSample, env_index: int = 0, *,
             ground_geom_id: int | None = None,
             ball_geom_id: int | None = None,
             ball_body_id: int | None = None,
             trunk_body_id: int | None = None,
             foot_geom_ids=(),
             robot_link_body_ids=()):
    """Mutate ``model`` in place with env ``env_index``'s DR values.

    Every target is optional — pass only the ids your model has; ``None`` /
    empty entries are skipped.
    """
    i = int(env_index)

    # ── terrain / world ──────────────────────────────────────────────
    if ground_geom_id is not None:
        model.geom_friction[ground_geom_id, 0] = dr.terrain.ground_friction[i]
        model.geom_solref[ground_geom_id, 1] = _bounce_to_dampratio(
            dr.terrain.ground_restitution[i])
    # Sloped pitch via tilted gravity (global; no terrain rebuild).
    model.opt.gravity[:] = dr.terrain.gravity_vector()[i]

    # ── robot mass / inertia / COM / gains ───────────────────────────
    for col, body_id in enumerate(robot_link_body_ids):
        model.body_mass[body_id] *= dr.robot.link_mass_scale[i, col]
    if trunk_body_id is not None:
        model.body_mass[trunk_body_id] *= dr.robot.base_mass_scale[i]
        model.body_mass[trunk_body_id] += dr.robot.payload_mass[i]
        model.body_ipos[trunk_body_id] += dr.robot.com_offset[i]
        model.body_inertia[trunk_body_id] *= dr.robot.inertia_scale[i]
    if model.nu > 0:  # position-actuator PD gains
        model.actuator_gainprm[:, 0] *= dr.robot.kp_scale[i]
        model.actuator_biasprm[:, 1] *= dr.robot.kp_scale[i]
        model.actuator_biasprm[:, 2] *= dr.robot.kd_scale[i]
    if model.nv > 0:
        model.dof_frictionloss[:] += dr.robot.joint_friction[i]
        model.dof_damping[:] += dr.robot.joint_damping[i]

    # ── ball ─────────────────────────────────────────────────────────
    if ball_body_id is not None:
        model.body_mass[ball_body_id] = dr.ball.mass[i]
    if ball_geom_id is not None:
        model.geom_size[ball_geom_id, 0] = dr.ball.radius[i]
        model.geom_friction[ball_geom_id, 0] = dr.ball.friction[i]
        model.geom_friction[ball_geom_id, 2] = dr.ball.rolling_friction[i]
        model.geom_solref[ball_geom_id, 1] = _bounce_to_dampratio(
            dr.ball.restitution[i])

    # ── foot↔ground contact pair (per-geom proxy) ────────────────────
    for gid in foot_geom_ids:
        model.geom_friction[gid, 0] = dr.contact.foot_ground_friction[i]


__all__ = ["apply_dr"]
