"""Apply a Pitchfork DR sample inside an Isaac Lab environment.

Isaac Lab (built on Isaac Sim / PhysX) is GPU-batched like Genesis, so the DR
sample's ``(N, …)`` arrays map onto the env dimension. Isaac Lab also ships its
own ``events`` / ``EventTermCfg`` randomization system — Pitchfork complements
it: use Pitchfork as the single source of truth for *what* to randomize across
all your backends (MuJoCo eval, Genesis training, Isaac Lab training) and write
its sampled values into the PhysX views.

Pitchfork emits NumPy; Isaac Lab works in torch tensors on CUDA. Convert at the
boundary with ``torch.as_tensor(arr, device=env.device)``.

⚠️ The view/attribute names below (``robot.root_physx_view``,
``set_dof_stiffnesses`` …) follow Isaac Lab's articulation/rigid-body view API;
confirm against your installed version. torch + isaaclab are imported lazily.
"""

from __future__ import annotations

import numpy as np

import pitchfork as pf


def apply_dr_isaaclab(env, dr: pf.DRSample, *, robot_view, ball_view):
    """Write build-time DR values into Isaac Lab PhysX views.

    ``env`` is your ``ManagerBasedRLEnv`` (used for ``env.device`` and
    ``env.num_envs``); ``robot_view`` / ``ball_view`` are the PhysX tensor
    views for the articulation and the ball rigid body.
    """
    torch = __import__("torch")  # lazy
    dev = env.device

    def t(arr):
        return torch.as_tensor(np.asarray(arr), device=dev, dtype=torch.float32)

    env_ids = torch.arange(env.num_envs, device=dev)

    # ── robot PD gains, joint damping/friction ───────────────────────
    stiffness = robot_view.get_dof_stiffnesses().clone()
    damping = robot_view.get_dof_dampings().clone()
    stiffness *= t(dr.robot.kp_scale).unsqueeze(-1)
    damping *= t(dr.robot.kd_scale).unsqueeze(-1)
    damping += t(dr.robot.joint_damping).unsqueeze(-1)
    robot_view.set_dof_stiffnesses(stiffness, env_ids)
    robot_view.set_dof_dampings(damping, env_ids)

    # ── robot link masses (per-link) + trunk payload ─────────────────
    masses = robot_view.get_masses().clone()                  # (N, num_links)
    masses *= t(dr.robot.link_mass_scale)
    masses[:, 0] += t(dr.robot.payload_mass)                  # trunk = link 0 (example)
    robot_view.set_masses(masses, env_ids)

    # ── ball mass / friction / restitution ───────────────────────────
    ball_masses = ball_view.get_masses().clone()
    ball_masses[:, 0] = t(dr.ball.mass)
    ball_view.set_masses(ball_masses, env_ids)
    # material props layout: (..., [static_friction, dynamic_friction, restitution])
    ball_mat = ball_view.get_material_properties().clone()
    ball_mat[..., 0] = t(dr.ball.friction).unsqueeze(-1)
    ball_mat[..., 1] = t(dr.ball.friction).unsqueeze(-1)
    ball_mat[..., 2] = t(dr.ball.restitution).unsqueeze(-1)
    ball_view.set_material_properties(ball_mat, env_ids)

    # ── ground friction + tilted gravity ─────────────────────────────
    # Ground material via the terrain's physics material; gravity is global in
    # PhysX, so emulate slope by rotating the robot's "up" or by a small
    # constant base wrench from Pitchfork's PushScheduler instead.
    return dr


def make_runtime(env, cfg: pf.DomainRandConfig):
    """Per-step processors, sized from the Isaac Lab env."""
    rng = np.random.default_rng(env.cfg.seed if hasattr(env.cfg, "seed") else 0)
    n = env.num_envs
    return dict(
        pusher=pf.PushScheduler(cfg.push, n, control_dt=env.step_dt, rng=rng),
        actuator=pf.ActuatorModel(cfg.actuator, n, env.action_space.shape[-1],
                                  env.step_dt, rng),
        perception=pf.PerceptionModel(cfg.perception, n, 8, rng),
    )


if __name__ == "__main__":
    print("Reference adapter — see apply_dr_isaaclab / make_runtime. "
          "Needs Isaac Lab + torch to run.")
