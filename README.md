# 🍴 Pitchfork

**Domain randomization for humanoid robot soccer.**

[![CI](https://github.com/htwk-robots/pitchfork/actions/workflows/ci.yml/badge.svg)](https://github.com/htwk-robots/pitchfork/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)
![license](https://img.shields.io/badge/license-MIT-green)

A small, dependency-light (**pure-NumPy**) sim-to-real toolkit you can drop into
any humanoid-soccer RL project so you don't have to re-implement domain
randomization for every robot, skill, or simulator. Configure it once, sample
once per scene build, and apply the values through whatever simulator you train
in — **Isaac Lab, MuJoCo, and Genesis** all work because Pitchfork imports no
physics engine.

It was extracted from the HTWK Robots RoboCup-HSL training stack and generalized
into a reusable library.

## Why

Most DR code is welded to one env class and one robot. Pitchfork separates
**what to randomize** (declarative config) from **how to apply it** (your
simulator binding), and it covers the parts soccer projects usually skip —
notably the **ball** (mass, friction, bounce, roll, drag, COM imbalance),
**perception** (the ball isn't always seen!), **actuator dynamics**, and
**latency** — not just robot mass and friction.

## Install

```bash
pip install -e .            # from this directory
pip install -e .[dev]       # + pytest, pytest-cov, ruff
```

Requires Python ≥ 3.10 and NumPy. **No simulator dependency.**

## Randomization domains

Domains split by *when* they act:

**Build-time** — sampled once per scene build via `sample_dr`:

| Domain | Config | What it covers |
|--------|--------|----------------|
| **robot** | `RobotDRConfig` | PD-gain & motor-strength scaling, joint friction/damping, base + **per-link** mass, **inertia**, trunk COM jitter, **payload**, encoder calibration offsets |
| **ball** ⚽ | `BallDRConfig` | mass, radius, sliding & rolling friction, restitution (bounce), linear/angular drag, COM imbalance, kickoff spawn jitter |
| **terrain** | `TerrainDRConfig` | ground **static & dynamic** friction, restitution, field slope (tilted gravity), gravity magnitude |
| **contact** | `ContactDRConfig` | **foot↔ball** and **foot↔ground** friction + foot↔ball restitution (the contact *pairs* that decide a kick) |

**Per-reset** — re-drawn each episode:

| Domain | Config | What it covers |
|--------|--------|----------------|
| **init_state** | `InitialStateDRConfig` | reset joint pose, base orientation/height, base linear & angular velocity |

**Per-step** — stateful processors you construct and call in the loop:

| Domain | Class | What it covers |
|--------|-------|----------------|
| **push** | `PushScheduler` | Poisson-timed base-frame impulse perturbations |
| **latency** | `DelayBuffer` | per-env integer-step action / observation delay |
| **obs_noise** | `add_obs_noise`, `GyroDrift` | per-step Gaussian sensor noise + persistent per-env bias + **time-varying gyro drift** |
| **actuator** | `ActuatorModel` | torque/velocity saturation, first-order response lag, backlash/deadband |
| **perception** 👁️ | `PerceptionModel` | detection noise + bias, latency, **dropout / occlusion** (object "not seen") |
| **obs_dropout** | `ObsDropout` | stale-frame / packet-loss on the whole observation |
| **timing** | `ControlRateJitter` | jittered control timestep |

**Meta** — ramp or adapt the ranges over training:

| Tool | What it does |
|------|--------------|
| `curriculum.scaled(cfg, p)` | returns a config with every range/magnitude scaled by `p ∈ [0,1]` (0 → no DR, 1 → full) |
| `curriculum.AutoDR` | online controller that widens/narrows ranges from a performance metric |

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

bias    = pf.sample_sensor_bias(cfg.obs_noise, num_envs, num_joints=22, rng=rng)
pusher  = pf.PushScheduler(cfg.push, num_envs, control_dt=0.02, rng=rng)
act     = pf.ActuatorModel(cfg.actuator, num_envs, 22, control_dt=0.02, rng=rng)
percept = pf.PerceptionModel(cfg.perception, num_envs, num_objects=8, rng=rng)
delay   = pf.DelayBuffer(cfg.latency.obs, num_envs, feature_dim=86, rng=rng)

# ── per control step ──────────────────────────────────────────────
targets = act.process(policy_targets)            # actuator dynamics
sim.apply_base_wrench(*pusher.step())            # base perturbation

raw    = sim.read_sensors()
noised = pf.add_obs_noise(cfg=cfg.obs_noise, rng=rng, bias=bias, **raw)
ball_pos, ball_seen = percept.process(true_object_positions)   # vision pipeline
obs    = build_obs(noised, ball_pos, ball_seen)
obs    = delay.push(obs)                          # observation latency
```

See [`examples/integration_walkthrough.py`](examples/integration_walkthrough.py)
for a fully annotated, runnable sketch (simulator stubbed).

## Simulator bindings

Pitchfork is the single source of truth for *what* to randomize; a thin,
import-safe adapter pushes the sampled NumPy arrays into your engine. The same
`DomainRandConfig` drives all three — randomize identically across MuJoCo eval
and Genesis / Isaac Lab training.

```python
from pitchfork.adapters import mujoco as mjx     # mjModel field edits (per model)
from pitchfork.adapters import genesis as gx     # batched scene entities, (N,…)→envs
from pitchfork.adapters import isaaclab as ix     # PhysX views, NumPy→torch boundary

mjx.apply_dr(model, dr, ground_geom_id=..., ball_body_id=...)   # MuJoCo
gx.apply_dr(dr, robot=robot_entity, ball=ball_entity)            # Genesis
ix.apply_dr(dr, robot_view=art_view, ball_view=rb_view, device=env.device)  # Isaac Lab
```

Each adapter lazy-imports its engine, so importing one never requires the
others. They target the versions pinned in the test suite (`mujoco>=3`,
`genesis-world>=1.1`, Isaac Lab via PhysX views) — see
[`tests/test_adapters.py`](tests/test_adapters.py) for runnable usage.

**How each is tested**

| Engine | Test | Runs in CI |
|--------|------|------------|
| MuJoCo | real model built on CPU, DR applied, stepped, fields asserted | ✅ `adapters-cpu` |
| Genesis | real headless **CPU** scene, DR applied, stepped | ✅ `adapters-genesis` (isolated) |
| Isaac Lab | fake PhysX views (mapping math + NumPy→torch), CPU torch | ✅ `adapters-cpu` |
| Isaac Lab (real) | [`scripts/verify_isaaclab.py`](scripts/verify_isaaclab.py) on a GPU box | ⛔ GPU-only — manual / nightly self-hosted ([workflow](.github/workflows/isaaclab-gpu.yml)) |

Isaac Sim has no CPU path, so a *real* Isaac Lab run can't go on a hosted
runner; the fake-view test pins the adapter's mapping logic on every push, and
the GPU smoke test runs on demand on a self-hosted runner.

## Teacher–student (privileged obs)

```python
teacher_input = np.concatenate([proprio_obs, dr.as_privileged_obs()], axis=1)
priv_dim      = pf.DRSample.privileged_dim(cfg)   # know the width ahead of time
```

Which build-time domains go into the privileged vector (and their order) is set
by `cfg.privileged_domains` (default `("robot", "ball", "terrain", "contact")`).
The student then trains on proprio only.

## Curriculum

```python
# Manual ramp over training progress p ∈ [0, 1]:
dr = pf.sample_dr(pf.scaled(cfg, p), num_envs, rng)

# Or adapt automatically from a success metric:
adr = pf.AutoDR(cfg, raise_threshold=0.7, lower_threshold=0.4)
adr.update(success_rate_ema)            # call each iteration
dr  = pf.sample_dr(adr.config(), num_envs, rng)
```

## Granular control

```python
cfg = pf.DomainRandConfig()
cfg.ball.enabled = False                  # turn off a whole domain
cfg.ball.friction_range = (0.2, 0.9)      # narrow / widen one axis
cfg.terrain.slope_range = (0.0, 0.0)      # disable one axis (degenerate range)

cfg = pf.DomainRandConfig(enabled=False)  # master off — every domain disabled
```

Disabled domains still return nominal samples, so the privileged-obs shape and
your simulator-binding code stay identical whether DR is on or off.

## Design notes

- **Simulator-agnostic.** Pitchfork only produces NumPy arrays; it never imports
  a physics engine. You own the (small) binding that pushes values in.
- **Per-env vectorized.** Every sample is shaped `(num_envs, …)` for massively
  parallel training.
- **Deterministic.** Pass your own `np.random.Generator`; nothing touches the
  global RNG.
- **Noise at the source.** `add_obs_noise` perturbs raw sensor channels before
  your feature builder, matching the real sensor model.
- **Stateful processors reset cleanly.** Every per-step class has `reset(env_mask)`
  for partial (per-env) episode resets.

## Development

```bash
pip install -e .[dev]          # core only — pure-NumPy
ruff check .                   # lint
pytest                         # core tests, 100% coverage (gate)

# Optional simulator extras enable the matching adapter tests:
pip install -e .[dev,sim]      # MuJoCo + CPU torch (Isaac fake-view)
pip install -e .[dev,genesis]  # Genesis CPU backend
pytest tests/test_adapters.py --no-cov
```

The pure-NumPy core is held at **100% line coverage** (`--cov-fail-under=100`);
adapters are excluded from that gate (they're engine-specific and tested by the
integration tests above, which `importorskip` when the engine is absent).

CI runs on Python 3.10–3.13 via both [GitHub Actions](.github/workflows/ci.yml)
and [GitLab CI](.gitlab-ci.yml): a `core` matrix (engine-free), an `adapters-cpu`
job (MuJoCo real + Isaac Lab fake), and an isolated `adapters-genesis` job. The
real Isaac Lab GPU smoke test is a separate gated
[self-hosted workflow](.github/workflows/isaaclab-gpu.yml).

## License

MIT.
