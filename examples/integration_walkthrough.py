"""Sketch: wiring Pitchfork into any vectorized soccer env.

Simulator-agnostic walkthrough — it imports NO physics engine. The simulator
calls are stubbed (see ``FakeSim``) so you can see exactly where each DR value
plugs in, and so this file runs in CI. For engine-specific bindings see the
``pitchfork.adapters.{mujoco,genesis,isaaclab}`` modules (with runnable usage
in ``tests/test_adapters.py``).

Run it:  python examples/integration_walkthrough.py
"""

import numpy as np

import pitchfork as pf


class FakeSim:
    """Stand-in for the bits of a simulator binding Pitchfork talks to."""

    def set_ground_friction(self, mu):        ...
    def set_link_mass_scale(self, scale):     ...
    def set_pd_gains(self, kp_scale, kd_scale): ...
    def set_ball_mass(self, m):               ...
    def set_ball_friction(self, mu):          ...
    def set_ball_restitution(self, e):        ...
    def set_gravity(self, vec3):              ...
    def apply_base_wrench(self, force, torque): ...
    def read_sensors(self):
        n = 1024
        return dict(
            root_quat=np.zeros((n, 4), np.float32),
            lin_vel=np.zeros((n, 3), np.float32),
            ang_vel=np.zeros((n, 3), np.float32),
            dof_pos=np.zeros((n, 22), np.float32),
            dof_vel=np.zeros((n, 22), np.float32),
        )


def build_scene(sim, cfg, num_envs, rng):
    # ── sample everything once, push into the simulator ──────────────
    dr = pf.sample_dr(cfg, num_envs, rng)
    sim.set_ground_friction(dr.terrain.ground_friction)
    sim.set_gravity(dr.terrain.gravity_vector())          # tilted = sloped pitch
    sim.set_pd_gains(dr.robot.kp_scale, dr.robot.kd_scale)
    sim.set_link_mass_scale(dr.robot.link_mass_scale)
    sim.set_ball_mass(dr.ball.mass)
    sim.set_ball_friction(dr.ball.friction)
    sim.set_ball_restitution(dr.ball.restitution)

    # Persistent sensor bias + per-step machinery.
    bias = pf.sample_sensor_bias(cfg.obs_noise, num_envs, 22, rng)
    pusher = pf.PushScheduler(cfg.push, num_envs, control_dt=0.02, rng=rng)
    obs_delay = pf.DelayBuffer(cfg.latency.obs, num_envs, feature_dim=86, rng=rng)
    return dr, bias, pusher, obs_delay


def control_step(sim, cfg, rng, bias, pusher, obs_delay, build_obs):
    # ── per-step perturbations ───────────────────────────────────────
    force, torque = pusher.step()
    sim.apply_base_wrench(force, torque)   # re-apply each substep in Genesis

    # ── noisy, biased, delayed observation ───────────────────────────
    raw = sim.read_sensors()
    noised = pf.add_obs_noise(cfg=cfg.obs_noise, rng=rng, bias=bias, **raw)
    obs = build_obs(**noised)              # your feature builder -> (N, obs_dim)
    return obs_delay.push(obs)             # stale view = action/obs latency


def main():
    rng = np.random.default_rng(0)
    num_envs = 1024

    cfg = pf.DomainRandConfig()
    # Example competition tweaks: heavier under-inflated ball, slick turf.
    cfg.ball.mass_range = (0.14, 0.16)
    cfg.ball.friction_range = (0.2, 0.9)
    cfg.terrain.ground_friction_range = (0.4, 1.6)

    sim = FakeSim()
    dr, bias, pusher, obs_delay = build_scene(sim, cfg, num_envs, rng)

    print("privileged obs dim:", pf.DRSample.privileged_dim(cfg))
    print("teacher privileged obs:", dr.as_privileged_obs().shape)

    build_obs = lambda **raw: np.zeros((num_envs, 86), np.float32)
    for _ in range(3):
        obs = control_step(sim, cfg, rng, bias, pusher, obs_delay, build_obs)
        print("obs:", obs.shape)


if __name__ == "__main__":
    main()
