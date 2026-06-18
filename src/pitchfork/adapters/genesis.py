"""Apply a Pitchfork ``DRSample`` to Genesis entities (genesis-world >= 1.1).

Genesis is natively batched (``n_envs`` parallel copies), so the sample's
``(N, …)`` arrays map one-to-one onto envs — this is Pitchfork's best-fit
training backend.

``torch`` is imported lazily (Genesis already depends on it). The functions
operate on the ``RigidEntity`` objects returned by ``scene.add_entity`` and
only call methods that exist in genesis-world 1.1's API (verified in tests):
``set_dofs_kp`` / ``set_dofs_kv`` / ``set_dofs_frictionloss`` /
``set_dofs_damping`` (robot), ``set_friction`` / ``set_links_inertial_mass``
(friction + per-env mass).

Limitations
-----------
* Per-env friction would use ``set_friction_ratio`` (per-link); ``set_friction``
  applies one coefficient to the whole entity, so we use the per-env mean.
* Gravity is global in Genesis; emulate a sloped pitch with Pitchfork's
  ``PushScheduler`` (a small constant base wrench) instead of tilting gravity.
"""

from __future__ import annotations

import numpy as np

from ..sample import DRSample


def _t(arr, ref):
    """NumPy → torch tensor matching ``ref``'s dtype/device."""
    import torch
    return torch.as_tensor(np.asarray(arr), dtype=ref.dtype, device=ref.device)


def apply_robot(robot, dr: DRSample):
    """Apply per-env PD gains, joint friction and damping to an articulation."""
    import torch
    n_dofs = robot.n_dofs
    kp0 = torch.as_tensor(robot.get_dofs_kp())
    kv0 = torch.as_tensor(robot.get_dofs_kv())
    kp_scale = _t(dr.robot.kp_scale, kp0)[:, None]
    kd_scale = _t(dr.robot.kd_scale, kv0)[:, None]
    robot.set_dofs_kp(kp0[None, :] * kp_scale)
    robot.set_dofs_kv(kv0[None, :] * kd_scale)

    jf = _t(dr.robot.joint_friction, kp0)[:, None].expand(-1, n_dofs)
    jd = _t(dr.robot.joint_damping, kp0)[:, None].expand(-1, n_dofs)
    robot.set_dofs_frictionloss(jf)
    robot.set_dofs_damping(jd)


def apply_ball(ball, dr: DRSample):
    """Apply per-env mass and (mean) friction to the ball entity.

    Per-env mass uses ``set_mass_shift`` (a per-env delta on the base mass);
    ``set_links_inertial_mass`` is global (one value across envs) in this
    Genesis version. Friction is set globally to the per-env mean (per-env
    friction would need ``set_friction_ratio``).
    """
    import torch
    base = torch.as_tensor(ball.get_links_inertial_mass())   # (n_links,)
    target = _t(dr.ball.mass, base)                          # (N,)
    shift = target[:, None] - base[None, :]                  # (N, n_links)
    ball.set_mass_shift(shift)
    ball.set_friction(float(np.mean(dr.ball.friction)))


def apply_dr(dr: DRSample, *, robot=None, ball=None):
    """Apply the build-time DR sample to whichever entities are provided."""
    if robot is not None:
        apply_robot(robot, dr)
    if ball is not None:
        apply_ball(ball, dr)


__all__ = ["apply_dr", "apply_robot", "apply_ball"]
