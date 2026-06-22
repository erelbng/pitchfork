"""Simulator-adapter tests.

Two tiers:
  * **Tier 1 — fakes** (always run): duck-typed views/entities verify the
    mapping math + NumPy→torch conversion without any physics engine.
  * **Tier 2 — real engines** (``importorskip``): build a real scene on CPU,
    apply the DR, step, and assert it runs / fields changed.

Isaac Lab has no CPU/no-GPU path, so only its Tier-1 (fake-view) test exists
here; a real run lives in ``scripts/verify_isaaclab.py`` (GPU, manual/nightly).
"""

import numpy as np
import pytest

import pitchfork as pf

N = 8


def _dr(num_envs=N, seed=0):
    cfg = pf.DomainRandConfig()
    return pf.sample_dr(cfg, num_envs, np.random.default_rng(seed))


# ══ Genesis — Tier 1 (fake entities, needs only torch) ════════════════


class _FakeDofEntity:
    def __init__(self, n_dofs):
        import torch
        self.n_dofs = n_dofs
        self._kp = torch.ones(n_dofs)
        self._kv = torch.full((n_dofs,), 0.5)
        self.set = {}

    def get_dofs_kp(self):
        return self._kp

    def get_dofs_kv(self):
        return self._kv

    def set_dofs_kp(self, v):
        self.set["kp"] = v

    def set_dofs_kv(self, v):
        self.set["kv"] = v

    def set_dofs_frictionloss(self, v):
        self.set["fl"] = v

    def set_dofs_damping(self, v):
        self.set["damp"] = v


class _FakeBall:
    def __init__(self):
        import torch
        self._m = torch.ones(1)
        self.set = {}

    def get_links_inertial_mass(self):
        return self._m

    def set_mass_shift(self, v):
        self.set["shift"] = v

    def set_friction(self, f):
        self.set["friction"] = f


def test_genesis_adapter_logic_fake():
    pytest.importorskip("torch")
    from pitchfork.adapters import genesis as gx

    dr = _dr()
    robot = _FakeDofEntity(n_dofs=6)
    ball = _FakeBall()
    gx.apply_dr(dr, robot=robot, ball=ball)

    kp = robot.set["kp"].numpy()
    assert kp.shape == (N, 6)
    # row i == nominal(1.0) * kp_scale[i]
    assert np.allclose(kp[:, 0], dr.robot.kp_scale)
    assert robot.set["kv"].numpy().shape == (N, 6)
    assert robot.set["fl"].numpy().shape == (N, 6)
    # ball mass is applied as a per-env shift off the base (fake base = 1.0)
    shift = ball.set["shift"].numpy()
    assert shift.shape == (N, 1)
    assert np.allclose(shift[:, 0] + 1.0, dr.ball.mass)
    assert ball.set["friction"] == pytest.approx(float(np.mean(dr.ball.friction)))


# ══ Genesis — Tier 2 (real headless CPU scene) ════════════════════════


def test_genesis_real_cpu_smoke():
    # genesis imports torch at import time; guard it FIRST so a torch-less env
    # SKIPS cleanly. importorskip("genesis") alone does not — genesis is
    # installed, so its import proceeds until the internal `import torch` fails,
    # and that ImportError propagates as a test failure, not a skip.
    pytest.importorskip("torch")
    gs = pytest.importorskip("genesis")
    from pitchfork.adapters import genesis as gx

    if not getattr(gs, "_initialized", False):
        try:
            gs.init(backend=gs.cpu, logging_level="error")
        except Exception:
            pass  # already initialized in this process

    scene = gs.Scene(show_viewer=False)
    scene.add_entity(gs.morphs.Plane())
    ball = scene.add_entity(gs.morphs.Sphere(radius=0.07, pos=(0, 0, 0.5)))
    scene.build(n_envs=N)

    dr = _dr()
    gx.apply_ball(ball, dr)          # set per-env mass + friction on real entity
    for _ in range(3):
        scene.step()                 # must not crash with DR applied
    assert np.asarray(ball.get_pos()).shape == (N, 3)


# ══ MuJoCo — Tier 2 (real model on CPU) ═══════════════════════════════

_MJCF = """
<mujoco>
  <worldbody>
    <geom name="floor" type="plane" size="5 5 .1"/>
    <body name="trunk" pos="0 0 1">
      <joint name="hinge" type="hinge" axis="0 1 0"/>
      <geom type="box" size=".1 .1 .2" mass="5"/>
    </body>
    <body name="ball" pos=".3 0 .1">
      <freejoint/>
      <geom name="ball" type="sphere" size=".07" mass=".15"/>
    </body>
  </worldbody>
  <actuator><position joint="hinge" kp="10"/></actuator>
</mujoco>
"""


def test_mujoco_real_apply_and_step():
    mujoco = pytest.importorskip("mujoco")
    from pitchfork.adapters import mujoco as mjx

    model = mujoco.MjModel.from_xml_string(_MJCF)
    floor = model.geom("floor").id
    ball_g = model.geom("ball").id
    ball_b = model.body("ball").id
    trunk_b = model.body("trunk").id

    dr = _dr()
    kp0 = float(model.actuator_gainprm[0, 0])
    mjx.apply_dr(model, dr, env_index=0, ground_geom_id=floor,
                 ball_geom_id=ball_g, ball_body_id=ball_b, trunk_body_id=trunk_b)

    # build-time fields written from env 0's draw
    assert model.body_mass[ball_b] == pytest.approx(dr.ball.mass[0], abs=1e-5)
    assert np.allclose(model.opt.gravity, dr.terrain.gravity_vector()[0], atol=1e-4)
    assert model.geom_friction[floor, 0] == pytest.approx(dr.terrain.ground_friction[0], abs=1e-5)
    assert model.geom_size[ball_g, 0] == pytest.approx(dr.ball.radius[0], abs=1e-5)
    assert model.actuator_gainprm[0, 0] == pytest.approx(kp0 * dr.robot.kp_scale[0], abs=1e-4)

    # and the perturbed model still simulates
    data = mujoco.MjData(model)
    for _ in range(20):
        mujoco.mj_step(model, data)
    assert np.all(np.isfinite(data.qpos))


def test_mujoco_partial_targets_ok():
    """Only some ids provided → no crash, gravity still applied."""
    mujoco = pytest.importorskip("mujoco")
    from pitchfork.adapters import mujoco as mjx
    model = mujoco.MjModel.from_xml_string(_MJCF)
    mjx.apply_dr(model, _dr(), env_index=1)  # all targets default to None
    assert np.allclose(model.opt.gravity, _dr().terrain.gravity_vector()[1], atol=1e-4)


# ══ Isaac Lab — Tier 1 (fake PhysX views, needs only torch) ═══════════


class _FakeArticView:
    def __init__(self, n, links, dofs):
        import torch
        self.stiff = torch.ones(n, dofs)
        self.damp = torch.full((n, dofs), 0.1)
        self.mass = torch.ones(n, links)
        self.set = {}

    def get_dof_stiffnesses(self):
        return self.stiff

    def get_dof_dampings(self):
        return self.damp

    def get_masses(self):
        return self.mass

    def set_dof_stiffnesses(self, v, ids):
        self.set["stiff"] = v

    def set_dof_dampings(self, v, ids):
        self.set["damp"] = v

    def set_masses(self, v, ids):
        self.set["mass"] = v


class _FakeBallView:
    def __init__(self, n):
        import torch
        self.mass = torch.ones(n, 1)
        self.mat = torch.ones(n, 1, 3)
        self.set = {}

    def get_masses(self):
        return self.mass

    def get_material_properties(self):
        return self.mat

    def set_masses(self, v, ids):
        self.set["mass"] = v

    def set_material_properties(self, v, ids):
        self.set["mat"] = v


def test_isaaclab_adapter_logic_fake():
    pytest.importorskip("torch")
    from pitchfork.adapters import isaaclab as ix

    dr = _dr()
    robot = _FakeArticView(N, links=4, dofs=6)
    ball = _FakeBallView(N)
    ix.apply_dr(dr, robot_view=robot, ball_view=ball, device="cpu")

    stiff = robot.set["stiff"].numpy()
    assert stiff.shape == (N, 6)
    assert np.allclose(stiff[:, 0], dr.robot.kp_scale)        # nominal 1.0 * scale
    mass = robot.set["mass"].numpy()
    assert mass.shape == (N, 4)
    # trunk (link 0) gets the payload added on top of the per-link scale
    assert np.allclose(mass[:, 0], dr.robot.link_mass_scale[:, 0] + dr.robot.payload_mass)
    bmat = ball.set["mat"].numpy()
    assert np.allclose(bmat[..., 2].squeeze(-1), dr.ball.restitution)
    assert np.allclose(ball.set["mass"].numpy()[:, 0], dr.ball.mass)
