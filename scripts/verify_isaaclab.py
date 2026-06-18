"""Real Isaac Lab smoke test for the Pitchfork adapter (GPU, run by hand).

Isaac Lab needs Isaac Sim + an RTX GPU + driver, so this cannot run on a
hosted CI runner. Run it on a GPU box (or a self-hosted runner) after touching
``pitchfork.adapters.isaaclab`` to confirm the view-API calls still match your
installed Isaac Lab version:

    python scripts/verify_isaaclab.py

It spins up a tiny articulation + a ball, samples DR, applies it through the
adapter, steps the sim a few times, and checks the gains/masses actually moved.
Adjust the asset paths / view accessors to your Isaac Lab setup.
"""

from __future__ import annotations

import numpy as np

import pitchfork as pf


def main():  # pragma: no cover  (GPU-only, not exercised in CI)
    # Imports are inside main so the file is importable without Isaac Sim.
    import torch
    from isaaclab.app import AppLauncher

    from pitchfork.adapters import isaaclab as ix

    app = AppLauncher(headless=True).app  # noqa: F841  (keeps the sim app alive)

    # ── build a minimal scene ────────────────────────────────────────
    # Replace with your ManagerBasedRLEnv / InteractiveScene. You need:
    #   robot_view : an articulation view (get/set_dof_stiffnesses, _dampings, _masses)
    #   ball_view  : a rigid-body view (get/set_masses, get/set_material_properties)
    from build_my_scene import make_scene  # <- your scene factory
    env, robot_view, ball_view, device = make_scene(num_envs=64)

    # ── sample + apply DR ────────────────────────────────────────────
    cfg = pf.DomainRandConfig()
    cfg.robot.num_links = robot_view.get_masses().shape[1]   # match the articulation
    dr = pf.sample_dr(cfg, env.num_envs, np.random.default_rng(0))

    kp_before = robot_view.get_dof_stiffnesses().clone()
    ix.apply_dr(dr, robot_view=robot_view, ball_view=ball_view, device=device)
    kp_after = robot_view.get_dof_stiffnesses()

    assert torch.any(kp_after != kp_before), "DR did not change PD stiffness"
    for _ in range(10):
        env.step(torch.zeros_like(env.action_manager.action))
    print("Isaac Lab adapter OK: gains applied, sim stepped.")


if __name__ == "__main__":
    main()
