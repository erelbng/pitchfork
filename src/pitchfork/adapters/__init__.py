"""Reference simulator bindings for applying a Pitchfork ``DRSample``.

Each adapter is **import-safe**: the physics engine is imported lazily inside
the functions (or not at all, when only NumPy array fields are touched), so
``import pitchfork.adapters.mujoco`` works even without that engine installed.

  * :mod:`pitchfork.adapters.mujoco`   — edits ``mjModel`` fields (per model)
  * :mod:`pitchfork.adapters.genesis`  — batched scene entities (``(N,…)`` arrays)
  * :mod:`pitchfork.adapters.isaaclab` — PhysX articulation / rigid-body views

These cover the build-time domains (robot, ball, terrain, contact). The
per-step / per-reset processors (push, latency, perception, …) are engine-
agnostic and used directly — see ``examples/integration_walkthrough.py``.

API surfaces differ across engine versions; the adapters target the versions
verified in the test suite (mujoco>=3, genesis-world>=1.1). Treat them as a
starting point and check method names against your install.
"""
