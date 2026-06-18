"""Apply a Pitchfork DR sample to a MuJoCo model (mujoco >= 3.0).

Pitchfork never imports MuJoCo; this adapter shows the mapping from a
``DRSample`` onto ``mjModel`` fields for ONE environment (MuJoCo's native API
is single-model). For vectorized rollouts, build one perturbed ``mjModel`` per
worker, or edit the batched fields in MJX.

⚠️ Field paths (``model.geom_friction`` etc.) are stable in MuJoCo 3.x, but the
body/geom/joint *indices* depend on your MJCF. Resolve them by name with
``model.body(name)`` / ``model.geom(name)`` for your robot — the indices below
are illustrative.

This file is a reference, not a CI target: it imports ``mujoco`` lazily so the
rest of the package needs no MuJoCo install.
"""

from __future__ import annotations

import numpy as np

import pitchfork as pf


def apply_dr_to_mjmodel(model, dr: pf.DRSample, env_index: int, *,
                        robot_geom_ids, foot_geom_ids, ball_geom_id,
                        ball_body_id, trunk_body_id):
    """Mutate ``model`` in place with env ``env_index``'s sampled DR values."""
    i = env_index

    # ── terrain / world ──────────────────────────────────────────────
    # geom 0 is conventionally the ground plane; resolve by name in practice.
    model.geom_friction[0, 0] = dr.terrain.ground_friction[i]      # sliding
    model.geom_solref[0, 1] = 1.0 - dr.terrain.ground_restitution[i]  # bounce proxy
    # Sloped pitch via tilted gravity (no terrain rebuild needed).
    model.opt.gravity[:] = dr.terrain.gravity_vector()[i]

    # ── robot mass / inertia / COM ───────────────────────────────────
    for gid, link in zip(robot_geom_ids, range(dr.robot.link_mass_scale.shape[1])):
        model.body_mass[gid] *= dr.robot.link_mass_scale[i, link]
    model.body_mass[trunk_body_id] *= dr.robot.base_mass_scale[i]
    model.body_mass[trunk_body_id] += dr.robot.payload_mass[i]
    model.body_ipos[trunk_body_id] += dr.robot.com_offset[i]
    model.body_inertia[trunk_body_id] *= dr.robot.inertia_scale[i]

    # ── actuator gains (PD) ──────────────────────────────────────────
    # MuJoCo position actuators: gainprm[0] ~ kp, biasprm[1] ~ -kp, [2] ~ -kd.
    model.actuator_gainprm[:, 0] *= dr.robot.kp_scale[i]
    model.actuator_biasprm[:, 1] *= dr.robot.kp_scale[i]
    model.actuator_biasprm[:, 2] *= dr.robot.kd_scale[i]
    model.dof_frictionloss[:] += dr.robot.joint_friction[i]
    model.dof_damping[:] += dr.robot.joint_damping[i]

    # ── ball ─────────────────────────────────────────────────────────
    model.body_mass[ball_body_id] = dr.ball.mass[i]
    model.geom_size[ball_geom_id, 0] = dr.ball.radius[i]
    model.geom_friction[ball_geom_id, 0] = dr.ball.friction[i]
    model.geom_friction[ball_geom_id, 2] = dr.ball.rolling_friction[i]
    model.geom_solref[ball_geom_id, 1] = 1.0 - dr.ball.restitution[i]

    # ── contact pairs (foot↔ball / foot↔ground) ──────────────────────
    # If you declare explicit <pair> contacts in MJCF, set their friction here;
    # otherwise MuJoCo combines per-geom friction. Foot geoms shown:
    for gid in foot_geom_ids:
        model.geom_friction[gid, 0] = dr.contact.foot_ground_friction[i]


def example():
    """Illustrative dry-run with a tiny hand-built model."""
    mujoco = __import__("mujoco")  # lazy; only needed to actually run this
    xml = """
    <mujoco>
      <worldbody>
        <geom name="floor" type="plane" size="5 5 0.1"/>
        <body name="trunk" pos="0 0 1">
          <freejoint/><geom type="box" size="0.1 0.1 0.2" mass="5"/>
        </body>
        <body name="ball" pos="0.3 0 0.1">
          <freejoint/><geom name="ball" type="sphere" size="0.07" mass="0.15"/>
        </body>
      </worldbody>
    </mujoco>"""
    model = mujoco.MjModel.from_xml_string(xml)
    cfg = pf.DomainRandConfig()
    dr = pf.sample_dr(cfg, num_envs=8, rng=np.random.default_rng(0))
    apply_dr_to_mjmodel(
        model, dr, env_index=0,
        robot_geom_ids=[], foot_geom_ids=[],
        ball_geom_id=model.geom("ball").id,
        ball_body_id=model.body("ball").id,
        trunk_body_id=model.body("trunk").id,
    )
    print("ball mass after DR:", model.body_mass[model.body("ball").id])
    print("gravity after DR:", model.opt.gravity)


if __name__ == "__main__":
    example()
