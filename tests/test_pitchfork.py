"""Smoke + invariant tests for Pitchfork. Pure-NumPy, no simulator needed."""

import numpy as np
import pytest

import pitchfork as pf

N = 64
SEED = 0


def rng():
    return np.random.default_rng(SEED)


# ── aggregate sample ──────────────────────────────────────────────────


def test_sample_dr_shapes():
    cfg = pf.DomainRandConfig()
    dr = pf.sample_dr(cfg, N, rng())
    assert dr.robot.kp_scale.shape == (N,)
    assert dr.ball.mass.shape == (N,)
    assert dr.terrain.gravity.shape == (N,)
    assert dr.robot.com_offset.shape == (N, 3)
    assert dr.robot.joint_pos_offset.shape == (N, cfg.robot.num_joints)


def test_privileged_obs_dim_matches():
    cfg = pf.DomainRandConfig()
    dr = pf.sample_dr(cfg, N, rng())
    priv = dr.as_privileged_obs()
    assert priv.dtype == np.float32
    assert priv.shape == (N, pf.DRSample.privileged_dim(cfg))


def test_privileged_domains_subset():
    cfg = pf.DomainRandConfig(privileged_domains=("ball",))
    dr = pf.sample_dr(cfg, N, rng())
    assert dr.as_privileged_obs().shape == (N, pf.BallDRSample.privileged_dim())


def test_disabled_is_nominal():
    cfg = pf.DomainRandConfig(enabled=False)
    dr = pf.sample_dr(cfg, N, rng())
    assert np.allclose(dr.robot.kp_scale, 1.0)
    assert np.allclose(dr.robot.joint_friction, 0.0)
    assert np.allclose(dr.terrain.gravity, 9.81)
    assert np.allclose(dr.terrain.slope, 0.0)
    # ball falls back to mid-range physical constants, not 1.0
    assert np.all(dr.ball.mass > 0)
    assert np.allclose(dr.ball.rolling_friction, 0.0)


def test_master_flag_propagates():
    cfg = pf.DomainRandConfig(enabled=False)
    assert not cfg.ball.enabled
    assert not cfg.terrain.enabled
    assert not cfg.latency.action.enabled


# ── ball ──────────────────────────────────────────────────────────────


def test_ball_within_ranges():
    cfg = pf.BallDRConfig()
    b = pf.sample_ball_dr(cfg, N, rng())
    assert np.all(b.mass >= cfg.mass_range[0]) and np.all(b.mass <= cfg.mass_range[1])
    assert np.all(b.restitution >= cfg.restitution_range[0])
    assert np.all(b.restitution <= cfg.restitution_range[1])
    assert b.privileged().shape == (N, pf.BallDRSample.privileged_dim())


def test_ball_spawn_offset_reset_redraws():
    cfg = pf.BallDRConfig()
    r = rng()
    b = pf.sample_ball_dr(cfg, N, r)
    o1 = b.spawn_offset(cfg, r)
    o2 = b.spawn_offset(cfg, r)
    assert o1.shape == (N, 2)
    assert not np.allclose(o1, o2)  # fresh draw each reset


# ── terrain ───────────────────────────────────────────────────────────


def test_gravity_vector_is_g():
    cfg = pf.TerrainDRConfig()
    t = pf.sample_terrain_dr(cfg, N, rng())
    g = t.gravity_vector()
    assert g.shape == (N, 3)
    mag = np.linalg.norm(g, axis=1)
    assert np.allclose(mag, t.gravity, atol=1e-4)
    assert np.all(g[:, 2] < 0)  # gravity points down


# ── push scheduler ────────────────────────────────────────────────────


def test_push_scheduler_bounds_and_duration():
    cfg = pf.PushConfig(interval_s=0.1, force_max=10.0, torque_max=2.0,
                        duration_steps=3)
    sched = pf.PushScheduler(cfg, N, control_dt=0.02, rng=rng())
    seen_push = False
    for _ in range(200):
        f, t = sched.step()
        assert f.shape == (N, 3) and t.shape == (N, 3)
        fmag = np.linalg.norm(f, axis=1)
        assert np.all(fmag <= cfg.force_max + 1e-4)
        if np.any(fmag > 0):
            seen_push = True
    assert seen_push


def test_push_disabled_is_zero():
    cfg = pf.PushConfig(enabled=False)
    sched = pf.PushScheduler(cfg, N, control_dt=0.02, rng=rng())
    f, t = sched.step()
    assert np.all(f == 0) and np.all(t == 0)


# ── latency ───────────────────────────────────────────────────────────


def test_delay_buffer_delays():
    cfg = pf.LatencyConfig(delay_steps_range=(2, 2))
    buf = pf.DelayBuffer(cfg, num_envs=4, feature_dim=1, rng=rng())
    frames = [np.full((4, 1), i, dtype=np.float32) for i in range(6)]
    outs = [buf.push(fr) for fr in frames]
    # With a fixed 2-step delay, frame i should appear at output i+2.
    assert np.allclose(outs[4], frames[2])
    assert np.allclose(outs[5], frames[3])


def test_delay_buffer_zero_delay_passthrough():
    cfg = pf.LatencyConfig(delay_steps_range=(0, 0))
    buf = pf.DelayBuffer(cfg, num_envs=4, feature_dim=3, rng=rng())
    x = rng().standard_normal((4, 3)).astype(np.float32)
    assert np.allclose(buf.push(x), x)


# ── obs noise ─────────────────────────────────────────────────────────


def _zeros_obs(num_joints=22):
    return dict(
        root_quat=np.zeros((N, 4), np.float32),
        lin_vel=np.zeros((N, 3), np.float32),
        ang_vel=np.zeros((N, 3), np.float32),
        dof_pos=np.zeros((N, num_joints), np.float32),
        dof_vel=np.zeros((N, num_joints), np.float32),
    )


def test_obs_noise_changes_values():
    cfg = pf.ObsNoiseConfig()
    out = pf.add_obs_noise(cfg=cfg, rng=rng(), **_zeros_obs())
    assert not np.allclose(out["dof_vel"], 0.0)
    assert out["dof_pos"].shape == (N, 22)


def test_obs_noise_disabled_is_identity():
    cfg = pf.ObsNoiseConfig(enabled=False)
    obs = _zeros_obs()
    out = pf.add_obs_noise(cfg=cfg, rng=rng(), **obs)
    for k in obs:
        assert np.allclose(out[k], obs[k])


def test_sensor_bias_is_persistent():
    cfg = pf.ObsNoiseConfig()
    bias = pf.sample_sensor_bias(cfg, N, num_joints=22, rng=rng())
    assert bias.ang_vel.shape == (N, 3)
    # Zero per-step sigmas -> output equals the (constant) bias every call.
    cfg2 = pf.ObsNoiseConfig(
        root_quat_sigma=0, lin_vel_sigma=0, ang_vel_sigma=0,
        dof_pos_sigma=0, dof_vel_sigma=0,
    )
    o1 = pf.add_obs_noise(cfg=cfg2, rng=rng(), bias=bias, **_zeros_obs())
    o2 = pf.add_obs_noise(cfg=cfg2, rng=rng(), bias=bias, **_zeros_obs())
    assert np.allclose(o1["ang_vel"], o2["ang_vel"])
    assert np.allclose(o1["ang_vel"], bias.ang_vel)


def test_robot_sample_within_ranges():
    cfg = pf.RobotDRConfig()
    r = pf.sample_robot_dr(cfg, N, rng())
    assert np.all(r.kp_scale >= cfg.kp_scale_range[0])
    assert np.all(r.kp_scale <= cfg.kp_scale_range[1])
    assert r.privileged().shape == (N, pf.RobotDRSample.privileged_dim())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
