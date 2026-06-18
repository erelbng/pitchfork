# 🍴 Pitchfork

**Domain randomization for humanoid robot soccer.**

A small, dependency-light (pure-NumPy) sim-to-real toolkit you can drop into
any humanoid-soccer RL project so you don't have to re-implement domain
randomization for every robot, skill, or simulator. Configure it once, sample
once per scene build, and apply the values through whatever simulator you
train in (Genesis, MuJoCo, Isaac, …).

It was extracted from the HTWK Robots RoboCup-HSL training stack and
generalized into a reusable library.

## Why

Most DR code is welded to one env class and one robot. Pitchfork separates
**what to randomize** (declarative config) from **how to apply it** (your
simulator binding), and it covers the parts soccer projects usually skip —
notably the **ball** (mass, friction, bounce, roll, drag, COM imbalance) and
**latency** — not just the robot.

## Install

```bash
pip install -e .            # from this directory
pip install -e .[dev]       # + pytest
```

Requires Python ≥ 3.10 and NumPy. No simulator dependency.

## Randomization domains

| Domain | Config | What it covers |
|--------|--------|----------------|
| **robot** | `RobotDRConfig` | PD-gain & motor-strength scaling, joint friction/damping, base/link mass, trunk COM jitter, encoder calibration offsets |
| **ball** | `BallDRConfig` | mass, radius, sliding & rolling friction, restitution (bounce), linear/angular drag, COM imbalance, kickoff spawn jitter |
| **terrain** | `TerrainDRConfig` | ground friction & restitution, field slope (via tilted gravity), gravity magnitude |
| **push** | `PushConfig` | Poisson-timed base-frame impulse perturbations |
| **latency** | `LatencyDRConfig` | per-env integer-step action/observation delay buffers |
| **obs_noise** | `ObsNoiseConfig` | per-step Gaussian sensor noise + persistent per-env sensor bias (IMU/encoder drift) |

## Quick start

```python
import numpy as np
import pitchfork as pf

cfg = pf.DomainRandConfig()                 # sane RoboCup-HSL defaults
rng = np.random.default_rng(0)
num_envs = 1024

# ── once per scene build ──────────────────────────────────────────
dr = pf.sample_dr(cfg, num_envs, rng)
sim.set_ground_friction(dr.terrain.ground_friction)
sim.set_gravity(dr.terrain.gravity_vector())     # tilt = sloped pitch
sim.set_pd_gains(dr.robot.kp_scale, dr.robot.kd_scale)
sim.set_ball_mass(dr.ball.mass)
sim.set_ball_friction(dr.ball.friction)
sim.set_ball_restitution(dr.ball.restitution)

bias   = pf.sample_sensor_bias(cfg.obs_noise, num_envs, num_joints=22, rng=rng)
pusher = pf.PushScheduler(cfg.push, num_envs, control_dt=0.02, rng=rng)
delay  = pf.DelayBuffer(cfg.latency.obs, num_envs, feature_dim=86, rng=rng)

# ── per control step ──────────────────────────────────────────────
force, torque = pusher.step()
sim.apply_base_wrench(force, torque)             # re-apply each substep in Genesis

raw    = sim.read_sensors()
noised = pf.add_obs_noise(cfg=cfg.obs_noise, rng=rng, bias=bias, **raw)
obs    = build_obs(**noised)                     # your feature builder
obs    = delay.push(obs)                          # stale view = latency
```

See [`examples/genesis_integration.py`](examples/genesis_integration.py) for a
fully annotated, runnable sketch with the simulator calls stubbed.

## Teacher–student (privileged obs)

For teacher–student sim-to-real, feed the ground-truth DR draw to the teacher:

```python
teacher_input = np.concatenate([proprio_obs, dr.as_privileged_obs()], axis=1)
priv_dim      = pf.DRSample.privileged_dim(cfg)   # know the width ahead of time
```

Which domains go into the privileged vector (and their order) is controlled by
`cfg.privileged_domains` (default `("robot", "ball", "terrain")`). The student
then trains on proprio only.

## Granular control

```python
cfg = pf.DomainRandConfig()
cfg.ball.enabled = False                  # turn off a whole domain
cfg.ball.friction_range = (0.2, 0.9)      # narrow / widen one axis
cfg.terrain.slope_range = (0.0, 0.0)      # disable one axis (degenerate range)

cfg = pf.DomainRandConfig(enabled=False)  # master off — every domain disabled
```

Disabled domains still return nominal samples (robot → 1.0/0.0, terrain →
g=9.81, ball → mid-range physical constants), so the privileged-obs shape and
your simulator-binding code stay identical whether DR is on or off.

## Design notes

- **Simulator-agnostic.** Pitchfork only produces NumPy arrays; it never
  imports a physics engine. You own the (small) binding that pushes values in.
- **Per-env vectorized.** Every sample is shaped `(num_envs, …)` for massively
  parallel training.
- **Deterministic.** Pass your own `np.random.Generator`; nothing touches the
  global RNG.
- **Noise at the source.** `add_obs_noise` perturbs raw sensor channels
  (quat, velocities, joint state) *before* your feature builder, matching the
  real sensor model rather than perturbing derived features.

## Tests

```bash
pytest
```

## License

MIT.
