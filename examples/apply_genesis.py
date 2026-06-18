"""Apply a Pitchfork DR sample to a Genesis scene (genesis-world >= 0.4).

Genesis is natively batched (``n_envs`` parallel copies on GPU), so the DR
sample's ``(N, …)`` arrays line up one-to-one with envs — this is Pitchfork's
best-fit backend for training.

⚠️ Genesis's Python API moves quickly; treat the calls below as the *shape* of
the integration and check method names against your installed version. The
project this library was extracted from applies per-env friction/mass via the
rigid solver and base wrenches via ``scene.rigid_solver.apply_links_external_force``
(re-applied every substep, since Genesis clears external forces each step).

Imports Genesis lazily, so the package itself needs no Genesis install.
"""

from __future__ import annotations

import numpy as np

import pitchfork as pf


def build_with_dr(scene, robot, ball, cfg: pf.DomainRandConfig, num_envs: int,
                  rng: np.random.Generator):
    """Sample DR and push the build-time values into a batched Genesis scene.

    Returns ``(dr, runtime)`` where ``runtime`` bundles the per-step processors
    you call inside the rollout loop.
    """
    dr = pf.sample_dr(cfg, num_envs, rng)

    # ── per-env friction / restitution (set on the geoms) ────────────
    # e.g. robot.set_friction_ratio(...) / solver field writes, per your version.
    robot.set_friction(dr.terrain.ground_friction)        # (N,)
    ball.set_friction(dr.ball.friction)                   # (N,)
    ball.set_mass(dr.ball.mass)                           # (N,)

    # ── PD gains (Genesis takes per-env kp/kd arrays) ────────────────
    nominal_kp, nominal_kd = robot.get_dofs_kp(), robot.get_dofs_kd()
    robot.set_dofs_kp(nominal_kp[None, :] * dr.robot.kp_scale[:, None])
    robot.set_dofs_kd(nominal_kd[None, :] * dr.robot.kd_scale[:, None])

    # ── tilted gravity for a sloped pitch (per-env if supported) ─────
    scene.set_gravity(dr.terrain.gravity_vector())        # (N, 3)

    runtime = DRRuntime(cfg, num_envs, rng)
    return dr, runtime


class DRRuntime:
    """Holds the stateful per-step / per-reset DR processors."""

    def __init__(self, cfg, num_envs, rng, *, num_joints=22, obs_dim=86,
                 num_tracked_objects=8, control_dt=0.02):
        self.cfg = cfg
        self.rng = rng
        self.pusher = pf.PushScheduler(cfg.push, num_envs, control_dt, rng)
        self.actuator = pf.ActuatorModel(cfg.actuator, num_envs, num_joints,
                                         control_dt, rng)
        self.perception = pf.PerceptionModel(cfg.perception, num_envs,
                                             num_tracked_objects, rng)
        self.obs_delay = pf.DelayBuffer(cfg.latency.obs, num_envs, obs_dim, rng)
        self.obs_dropout = pf.ObsDropout(cfg.obs_dropout, num_envs, obs_dim, rng)
        self.gyro = pf.GyroDrift(cfg.obs_noise, num_envs, rng)
        self.bias = pf.sample_sensor_bias(cfg.obs_noise, num_envs, num_joints, rng)

    def reset(self, env_mask=None):
        for proc in (self.actuator, self.perception, self.obs_delay,
                     self.obs_dropout, self.gyro):
            proc.reset(env_mask)

    def on_action(self, scene, robot, joint_targets):
        targets = self.actuator.process(joint_targets)     # actuator dynamics
        robot.control_dofs_position(targets)
        force, torque = self.pusher.step()                 # base perturbation
        scene.rigid_solver.apply_links_external_force(force, torque)  # per substep

    def on_obs(self, raw, true_object_pos, build_obs):
        # time-varying gyro drift folded into the persistent bias
        self.bias.ang_vel = self.bias.ang_vel + self.gyro.step()
        noised = pf.add_obs_noise(cfg=self.cfg.obs_noise, rng=self.rng,
                                  bias=self.bias, **raw)
        obj_pos, visible = self.perception.process(true_object_pos)
        obs = build_obs(noised=noised, obj_pos=obj_pos, visible=visible)
        obs = self.obs_delay.push(obs)
        return self.obs_dropout.push(obs)


if __name__ == "__main__":
    print("Reference adapter — see build_with_dr / DRRuntime. Needs Genesis to run.")
