# Changelog

All notable changes to Pitchfork are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/); versioning is [SemVer](https://semver.org/).

## [0.3.0]

### Added
- **Tested simulator adapters** under `pitchfork.adapters` (import-safe, lazy
  engine imports): `mujoco`, `genesis`, `isaaclab`.
- Adapter test tiers in `tests/test_adapters.py`: real CPU **MuJoCo** (build →
  apply → step → assert fields), real headless CPU **Genesis**, and **Isaac Lab**
  fake-view mapping tests (CPU torch). Engine tests `importorskip` cleanly.
- Optional install extras: `[mujoco]`, `[genesis]`, `[isaaclab]`, `[sim]`.
- CI split into a `core` matrix (engine-free, 100% gate), an `adapters-cpu` job
  (MuJoCo + Isaac fake), and an isolated `adapters-genesis` job — on both GitHub
  Actions and GitLab CI.
- Gated, self-hosted **Isaac Lab GPU** workflow + `scripts/verify_isaaclab.py`
  for the real (GPU-only) Isaac Lab smoke test.

### Changed
- Replaced the `examples/apply_*.py` reference sketches with the tested
  `pitchfork.adapters` package.
- Coverage gate (`--cov-fail-under=100`) now applies to the pure-NumPy core;
  adapters are excluded (engine-gated, covered by integration tests).

## [0.2.0]

### Added
- **Ball domain** (`BallDRConfig`): mass, radius, sliding & rolling friction,
  restitution, linear/angular drag, COM imbalance, per-reset spawn jitter.
- **Contact domain** (`ContactDRConfig`): foot↔ball and foot↔ground friction +
  foot↔ball restitution.
- **Perception domain** (`PerceptionModel`): object-detection noise, persistent
  bias, latency, and stochastic dropout/occlusion with a visibility mask.
- **Actuator dynamics** (`ActuatorModel`): torque/velocity saturation, first-order
  response lag (PT1), backlash/deadband.
- **Observation dropout** (`ObsDropout`): stale-frame / packet-loss emulation.
- **Initial-state randomization** (`sample_initial_state`): reset pose,
  orientation, height, base linear/angular velocity.
- **Control-rate jitter** (`ControlRateJitter`).
- **Time-varying gyro drift** (`GyroDrift`) on top of the constant sensor bias.
- **Robot extras**: per-link mass, whole-body inertia scale, trunk payload.
- **Terrain extras**: static-vs-dynamic friction ratio.
- **Curriculum** (`curriculum.scaled`, `curriculum.AutoDR`): ramp or adapt every
  range/magnitude by a single progress factor.
- Reference simulator adapters for MuJoCo, Genesis, and Isaac Lab.
- GitHub Actions + GitLab CI (lint + tests on Python 3.10–3.13), ruff config,
  coverage reporting.

### Changed
- Config restructured into composed per-domain sub-configs under
  `DomainRandConfig`; master `enabled=False` propagates to all domains.
- Privileged-obs assembly is now domain-selectable via `cfg.privileged_domains`.

## [0.1.0]

### Added
- Initial extraction from the RoboCup-HSL training stack: robot physical-param
  sampling, push perturbations, observation noise, latency buffers, and the
  teacher privileged-obs contract. Pure-NumPy, simulator-agnostic.
