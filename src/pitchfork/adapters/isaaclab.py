"""Apply a Pitchfork ``DRSample`` inside an Isaac Lab environment.

Isaac Lab (Isaac Sim / PhysX) is GPU-batched like Genesis, so the sample's
``(N, …)`` arrays map onto the env dimension. Pitchfork emits NumPy; Isaac Lab
works in CUDA torch tensors, so we convert at the boundary.

``torch`` is imported lazily. The functions operate on PhysX tensor *views*
(``robot_view`` = articulation view, ``ball_view`` = rigid-body view). The view
method names below follow Isaac Lab's articulation/rigid-body view API; confirm
against your installed version.

⚠️ Unlike the MuJoCo and Genesis adapters, this one is validated only against a
*fake* view in the test suite (the mapping math + NumPy→torch conversion). A
real run needs Isaac Sim + a GPU — see ``scripts/verify_isaaclab.py`` and the
gated CI workflow.
"""

from __future__ import annotations

import numpy as np

from ..sample import DRSample


def _to(arr, device):
    import torch
    return torch.as_tensor(np.asarray(arr), device=device, dtype=torch.float32)


def apply_dr(dr: DRSample, *, robot_view, ball_view=None, device="cpu",
             env_ids=None, trunk_link_index: int = 0):
    """Write build-time DR values into Isaac Lab PhysX views.

    ``robot_view`` must expose ``get_dof_stiffnesses/dampings`` +
    ``set_dof_stiffnesses/dampings`` and ``get_masses/set_masses``; ``ball_view``
    (optional) ``get_masses/set_masses`` and ``get/set_material_properties``.
    """
    import torch
    n = dr.robot.kp_scale.shape[0]
    if env_ids is None:
        env_ids = torch.arange(n, device=device)

    # ── robot PD gains + joint damping ───────────────────────────────
    stiffness = robot_view.get_dof_stiffnesses().clone()
    damping = robot_view.get_dof_dampings().clone()
    stiffness *= _to(dr.robot.kp_scale, device).unsqueeze(-1)
    damping *= _to(dr.robot.kd_scale, device).unsqueeze(-1)
    damping += _to(dr.robot.joint_damping, device).unsqueeze(-1)
    robot_view.set_dof_stiffnesses(stiffness, env_ids)
    robot_view.set_dof_dampings(damping, env_ids)

    # ── robot per-link mass + trunk payload ──────────────────────────
    # Map the sampled per-link scales onto the view's links; if the counts
    # differ, scale the overlapping prefix (set cfg.robot.num_links to match
    # your articulation for a 1:1 mapping).
    masses = robot_view.get_masses().clone()                # (N, n_links)
    k = min(masses.shape[1], dr.robot.link_mass_scale.shape[1])
    masses[:, :k] *= _to(dr.robot.link_mass_scale[:, :k], device)
    masses[:, trunk_link_index] += _to(dr.robot.payload_mass, device)
    robot_view.set_masses(masses, env_ids)

    # ── ball mass / friction / restitution ───────────────────────────
    if ball_view is not None:
        bm = ball_view.get_masses().clone()
        bm[:, 0] = _to(dr.ball.mass, device)
        ball_view.set_masses(bm, env_ids)
        # material props layout: (..., [static_friction, dynamic_friction, restitution])
        mat = ball_view.get_material_properties().clone()
        mat[..., 0] = _to(dr.ball.friction, device).unsqueeze(-1)
        mat[..., 1] = _to(dr.ball.friction, device).unsqueeze(-1)
        mat[..., 2] = _to(dr.ball.restitution, device).unsqueeze(-1)
        ball_view.set_material_properties(mat, env_ids)


__all__ = ["apply_dr"]
