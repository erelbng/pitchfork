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
    assert dr.robot.link_mass_scale.shape == (N, cfg.robot.num_links)
    assert dr.contact.foot_ball_friction.shape == (N,)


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
    assert r.payload_mass.shape == (N,)
    assert r.link_mass_scale.shape == (N, cfg.num_links)


# ── contact ───────────────────────────────────────────────────────────


def test_contact_within_ranges():
    cfg = pf.ContactDRConfig()
    c = pf.sample_contact_dr(cfg, N, rng())
    assert np.all(c.foot_ball_restitution >= cfg.foot_ball_restitution_range[0])
    assert np.all(c.foot_ball_restitution <= cfg.foot_ball_restitution_range[1])
    assert c.privileged().shape == (N, 3)


def test_terrain_static_ge_dynamic():
    t = pf.sample_terrain_dr(pf.TerrainDRConfig(), N, rng())
    assert np.all(t.ground_static_friction >= t.ground_friction - 1e-5)


# ── actuator ──────────────────────────────────────────────────────────


def test_actuator_lag_and_passthrough():
    # τ=0, no backlash → exact passthrough.
    cfg = pf.ActuatorDRConfig(response_time_range=(0, 0), backlash_range=(0, 0))
    m = pf.ActuatorModel(cfg, N, num_joints=22, control_dt=0.02, rng=rng())
    x = rng().standard_normal((N, 22)).astype(np.float32)
    assert np.allclose(m.process(x), x, atol=1e-5)


def test_actuator_lag_smooths_step():
    cfg = pf.ActuatorDRConfig(response_time_range=(0.1, 0.1), backlash_range=(0, 0))
    m = pf.ActuatorModel(cfg, 4, num_joints=2, control_dt=0.02, rng=rng())
    m.process(np.zeros((4, 2), np.float32))           # seed at 0
    out = m.process(np.ones((4, 2), np.float32))      # step to 1
    assert np.all(out > 0.0) and np.all(out < 1.0)    # partial move (lagged)
    assert m.torque_limit.shape == (4, 2)


def test_actuator_disabled_passthrough():
    m = pf.ActuatorModel(pf.ActuatorDRConfig(enabled=False), N, 22, 0.02, rng())
    x = rng().standard_normal((N, 22)).astype(np.float32)
    assert np.allclose(m.process(x), x)


# ── perception ────────────────────────────────────────────────────────


def test_perception_shapes_and_dropout():
    cfg = pf.PerceptionDRConfig(dropout_prob=0.5)
    K = 8
    m = pf.PerceptionModel(cfg, N, num_objects=K, rng=rng())
    truth = rng().standard_normal((N, K, 3)).astype(np.float32)
    saw_invisible = False
    for _ in range(50):
        pos, vis = m.process(truth)
        assert pos.shape == (N, K, 3) and vis.shape == (N, K)
        if not vis.all():
            saw_invisible = True
    assert saw_invisible  # dropout actually occludes some objects


def test_perception_disabled_is_truth():
    m = pf.PerceptionModel(pf.PerceptionDRConfig(enabled=False), N, 3, rng())
    truth = rng().standard_normal((N, 3, 3)).astype(np.float32)
    pos, vis = m.process(truth)
    assert np.allclose(pos, truth) and vis.all()


# ── obs dropout ───────────────────────────────────────────────────────


def test_obs_dropout_holds_then_refreshes():
    cfg = pf.ObsDropoutConfig(dropout_prob=1.0, max_stale_steps=2)
    d = pf.ObsDropout(cfg, 4, feature_dim=3, rng=rng())
    f0 = np.zeros((4, 3), np.float32)
    d.push(f0)                                   # establishes last
    f = [np.full((4, 3), i, np.float32) for i in range(1, 5)]
    o1 = d.push(f[0])
    o2 = d.push(f[1])                            # both dropped → held f0
    assert np.allclose(o1, f0) and np.allclose(o2, f0)
    o3 = d.push(f[2])                            # forced refresh after cap
    assert np.allclose(o3, f[2])


# ── initial state ─────────────────────────────────────────────────────


def test_initial_state_quat_normalized():
    s = pf.sample_initial_state(pf.InitialStateDRConfig(), N, 22, rng())
    assert s.base_quat.shape == (N, 4)
    norms = np.linalg.norm(s.base_quat, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)
    assert s.joint_pos_offset.shape == (N, 22)


# ── timing ────────────────────────────────────────────────────────────


def test_timing_jitter_band():
    cfg = pf.TimingDRConfig(nominal_dt=0.02, jitter_frac=0.1)
    j = pf.ControlRateJitter(cfg, N, rng())
    dt = j.step()
    assert dt.shape == (N,)
    assert np.all(dt >= 0.018 - 1e-6) and np.all(dt <= 0.022 + 1e-6)


# ── gyro drift ────────────────────────────────────────────────────────


def test_gyro_drift_walks_and_clips():
    cfg = pf.ObsNoiseConfig(gyro_drift_sigma=0.05, gyro_drift_clip=0.1)
    g = pf.GyroDrift(cfg, N, rng())
    last = g.step()
    moved = False
    for _ in range(200):
        d = g.step()
        if not np.allclose(d, last):
            moved = True
        last = d
        assert np.all(np.abs(d) <= cfg.gyro_drift_clip + 1e-6)
    assert moved


# ── curriculum / ADR ──────────────────────────────────────────────────


def test_curriculum_zero_collapses_ranges():
    cfg = pf.DomainRandConfig()
    z = pf.scaled(cfg, 0.0)
    # ranges collapse to midpoint
    lo, hi = z.ball.mass_range
    assert lo == pytest.approx(hi)
    # magnitudes go to zero
    assert z.push.force_max == 0.0
    assert z.obs_noise.lin_vel_sigma == 0.0
    # structural fields untouched
    assert z.robot.num_joints == cfg.robot.num_joints
    assert z.timing.nominal_dt == cfg.timing.nominal_dt
    # original config not mutated
    assert cfg.push.force_max > 0.0


def test_curriculum_one_is_identity():
    cfg = pf.DomainRandConfig()
    o = pf.scaled(cfg, 1.0)
    assert o.ball.mass_range == cfg.ball.mass_range
    assert o.push.force_max == cfg.push.force_max


def test_curriculum_disabled_samples_nominal():
    z = pf.scaled(pf.DomainRandConfig(), 0.0)
    dr = pf.sample_dr(z, N, rng())
    # collapsed ranges → (near-)constant draws
    assert np.allclose(dr.robot.kp_scale, dr.robot.kp_scale[0])


def test_autodr_raises_and_lowers():
    adr = pf.AutoDR(pf.DomainRandConfig(), raise_threshold=0.7,
                    lower_threshold=0.4, step=0.1, init_progress=0.5)
    adr.update(0.9)
    assert adr.progress == pytest.approx(0.6)
    adr.update(0.1)
    assert adr.progress == pytest.approx(0.5)
    adr.update(0.5)  # in the dead band → hold
    assert adr.progress == pytest.approx(0.5)
    assert isinstance(adr.config(), pf.DomainRandConfig)


# ── disabled branches ─────────────────────────────────────────────────


def test_disabled_branches_return_nominal():
    r = rng()
    # ball spawn offset disabled → zeros
    bcfg = pf.BallDRConfig(enabled=False)
    b = pf.sample_ball_dr(bcfg, N, r)
    assert np.all(b.spawn_offset(bcfg, r) == 0)
    # initial state disabled → zero offsets, identity-ish quat
    s = pf.sample_initial_state(pf.InitialStateDRConfig(enabled=False), N, 22, r)
    assert np.all(s.joint_pos_offset == 0)
    assert np.allclose(np.linalg.norm(s.base_quat, axis=1), 1.0)
    assert np.allclose(s.base_quat[:, 0], 1.0)  # w=1
    # sensor bias disabled → zeros
    bias = pf.sample_sensor_bias(pf.ObsNoiseConfig(enabled=False), N, 22, r)
    assert np.all(bias.ang_vel == 0) and np.all(bias.dof_pos == 0)
    # latency disabled → passthrough + zero delays
    lb = pf.DelayBuffer(pf.LatencyConfig(enabled=False), N, 3, r)
    assert np.all(lb.delay == 0)
    x = r.standard_normal((N, 3)).astype(np.float32)
    assert np.allclose(lb.push(x), x)
    # timing disabled → nominal dt
    tj = pf.ControlRateJitter(pf.TimingDRConfig(enabled=False, nominal_dt=0.02), N, r)
    assert np.allclose(tj.step(), 0.02)
    # gyro drift disabled (sigma=0) → zeros, early return
    g = pf.GyroDrift(pf.ObsNoiseConfig(gyro_drift_sigma=0.0), N, r)
    assert np.all(g.step() == 0)


# ── reset() paths (full + per-env mask) ───────────────────────────────


def test_reset_methods_clear_state():
    r = rng()
    mask = np.zeros(N, bool)
    mask[: N // 2] = True

    # actuator: reset before any process is a no-op; mask then full reset
    a = pf.ActuatorModel(pf.ActuatorDRConfig(response_time_range=(0.1, 0.1)),
                         N, 4, 0.02, r)
    a.reset()  # _out is None → early return
    a.process(np.ones((N, 4), np.float32))
    a.process(np.ones((N, 4), np.float32))
    a.reset(mask)
    assert np.all(a._out[mask] == 0.0)
    a.reset()
    assert a._out is None

    # obs dropout
    d = pf.ObsDropout(pf.ObsDropoutConfig(), N, 3, r)
    d.push(np.ones((N, 3), np.float32))
    d.reset(mask)
    d.reset()
    assert d._last is None

    # latency
    lb = pf.DelayBuffer(pf.LatencyConfig(delay_steps_range=(1, 2)), N, 3, r)
    lb.push(np.ones((N, 3), np.float32))
    lb.reset(mask)
    lb.reset()
    assert lb._filled == 0

    # perception
    p = pf.PerceptionModel(pf.PerceptionDRConfig(), N, 4, r)
    p.process(np.ones((N, 4, 3), np.float32))
    p.reset(mask)
    p.reset()
    assert np.all(p._occluded == 0)

    # gyro drift
    g = pf.GyroDrift(pf.ObsNoiseConfig(gyro_drift_sigma=0.05), N, r)
    g.step()
    g.reset(mask)
    assert np.all(g._drift[mask] == 0.0)
    g.reset()
    assert np.all(g._drift == 0.0)


# ── curriculum edge cases ─────────────────────────────────────────────


def test_curriculum_edge_cases():
    import dataclasses

    @dataclasses.dataclass
    class Weird:
        foo_range: tuple = ("a", "b")   # non-numeric range → returned unchanged
        n_steps: int = 3                # structural-ish → untouched
        count_max: float = 2.0          # magnitude → scaled

    w = pf.scaled(Weird(), 0.5)
    assert w.foo_range == ("a", "b")
    assert w.n_steps == 3
    assert w.count_max == pytest.approx(1.0)

    # integer ranges round-trip as ints
    z = pf.scaled(pf.DomainRandConfig(), 0.0)
    lo, hi = z.latency.obs.delay_steps_range
    assert isinstance(lo, int) and isinstance(hi, int) and lo == hi

    # non-dataclass input is rejected
    with pytest.raises(TypeError):
        pf.scaled(123, 0.5)

    # progress is clamped to [0, 1]
    cfg = pf.DomainRandConfig()
    assert pf.scaled(cfg, 5.0).ball.mass_range == cfg.ball.mass_range
    assert pf.scaled(cfg, -1.0).push.force_max == 0.0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
