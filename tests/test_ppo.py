from copy import deepcopy
import numpy as np
import pytest

from uavrec.data.wind_support import CFDWind, WindSupport
from uavrec.pipeline import paired_summary
from uavrec.planning.energy import power
from uavrec.planning.env import NavigationEnv
from uavrec.planning.grid import vec_world_to_local


def navigation(synthetic, replacements=None):
    case, cfg = synthetic
    cfg = deepcopy(cfg)
    cfg["online"].update(measure_every_s=5., measurement_noise_m_s=0.)
    cfg["uav"].update(max_duration_s=30.)
    cfg["ppo"].update(goal_radius_m=3., control_dt_s=2., enhanced=False, safety_shield=False)
    for key, values in (replacements or {}).items():
        cfg[key].update(values)
    truth = CFDWind(WindSupport(case.points(), case.ground, cfg), case.y())
    mission = dict(start=[40., 100., 60.], goal=[115., 100., 60.], noise_seed=11)

    class NoWind:
        def query(self, xyz, history, time):
            assert (history["uav_time_s"] <= time).all()
            return np.broadcast_to([11, 12, 13], (len(xyz), 3)), np.zeros(len(xyz), bool)

    return NavigationEnv(cfg, lambda *_: (mission, truth, NoWind()), ("set",))


def test_navigation_masks_acceleration_sampling_and_arrival(synthetic):
    env = navigation(synthetic)
    obs, _ = env.reset(seed=0)
    assert env.observation_space.contains(obs)
    np.testing.assert_array_equal(obs[7:].reshape(6, 5)[:, 1:], np.zeros((6, 4)))
    np.testing.assert_array_equal(env.frame(), np.eye(3))
    _, _, terminated, truncated, _ = env.step([100., 0., 0.])
    assert not terminated and not truncated
    np.testing.assert_allclose(env.velocity, [6., 0., 0.])
    for _ in range(20):
        _, _, terminated, truncated, info = env.step([1, 0, 0])
        if terminated or truncated:
            break
    assert terminated and info["arrived"] and info["energy_J"] > 0
    assert info["invalid_probes"] > 0
    np.testing.assert_array_equal(env.history["uav_time_s"], [5.])
    np.testing.assert_allclose(env.history["uav_uvw"], [[0., -2., .1]])


def test_navigation_hover_energy_and_timeout(synthetic):
    env = navigation(synthetic, {"uav": {"max_duration_s": 1.}})
    env.reset(seed=0)
    _, reward, terminated, truncated, info = env.step([0, 0, 0])
    expected, _ = power(np.zeros((1, 3)), np.zeros(3), vec_world_to_local(np.array([[0., -2., .1]])))
    assert not terminated and truncated and info["reason"] == "timeout" and reward < 0
    assert info["energy_J"] == pytest.approx(expected.item())


@pytest.mark.parametrize("override,reason,action", [
    ({"uav": {"max_airspeed_m_s": 1.}}, "airspeed", [1, 0, 0]),
    ({"uav": {"max_thrust_N": 1.}}, "thrust", [0, 0, 0]),
    ({"constraints": {"agl_min_m": 58.}}, "terrain_clearance", [0, 0, -1]),
])
def test_navigation_violations(synthetic, override, reason, action):
    env = navigation(synthetic, override)
    env.reset(seed=0)
    _, _, terminated, truncated, info = env.step(action)
    assert terminated and not truncated and not info["arrived"]
    assert info["reason"] == reason


def test_paired_failures_stay_in_denominator():
    rows = []
    for source, results in (("set", [True, True, False]), ("time", [True, False, False])):
        for index, arrived in enumerate(results):
            rows.append(dict(split="test_direction", mission=str(index), source=source,
                             arrived=arrived, reason="arrived" if arrived else "timeout",
                             energy_J=100 if source == "set" else 90, wall_seconds=1., duration_s=2.,
                             policy_sha256="shared", normalization_sha256="shared-scale", missions_sha256="shared-list"))
    result = paired_summary(rows)["test_direction"]
    assert result["set"]["feasible_arrival_rate"] == pytest.approx(2 / 3)
    assert result["time"]["failure_counts"] == {"timeout": 2}
    assert result["paired_feasible"] == 1 and result["paired_energy_delta_J"] == -10
    rows[-1]["policy_sha256"] = "different"
    with pytest.raises(ValueError, match="policy_sha256"):
        paired_summary(rows)


def test_enhanced_navigation_observation_and_shield(synthetic):
    class ZeroWind:
        def query(self, xyz, history, time):
            assert (history["uav_time_s"] <= time).all()
            return np.zeros((len(xyz), 3), dtype=float), np.ones(len(xyz), dtype=bool)

    case, cfg = synthetic
    cfg["online"].update(measure_every_s=5., measurement_noise_m_s=0.)
    cfg["uav"].update(max_duration_s=40., max_airspeed_m_s=10.)
    cfg["ppo"].update(goal_radius_m=4., control_dt_s=2., enhanced=True, safety_shield=True)
    truth = CFDWind(WindSupport(case.points(), case.ground, cfg), case.y())
    mission = dict(start=[40., 100., 28.], goal=[160., 100., 60.], noise_seed=11)

    env = NavigationEnv(cfg, lambda *_: (mission, truth, ZeroWind()), ("enhanced",))
    obs, _ = env.reset(seed=0)
    assert obs.shape == (60,)
    assert env.observation_space.contains(obs)
    assert np.isfinite(obs).all()

    # Command straight down while near minimum AGL -> shield should lift instead of crashing.
    _, _, terminated, truncated, info = env.step([0.0, 0.0, -1.0])
    assert not terminated and not truncated
    assert info["min_agl_m"] >= cfg["constraints"]["agl_min_m"]


def test_enhanced_reward_penalizes_energy_and_margin(synthetic):
    env_low = navigation(
        synthetic, {"ppo": {"enhanced": True, "safety_shield": False, "reward_energy": 0.5, "reward_safety_margin": 0.0}}
    )
    env_high = navigation(
        synthetic, {"ppo": {"enhanced": True, "safety_shield": False, "reward_energy": 4.0, "reward_safety_margin": 1.0}}
    )
    env_low.reset(seed=0)
    env_high.reset(seed=0)
    _, rw_low, _, _, _ = env_low.step([1.0, 0.0, 0.0])
    _, rw_high, _, _, _ = env_high.step([1.0, 0.0, 0.0])
    assert rw_high < rw_low


def test_enhanced_ppo_train_and_rollout_smoke(synthetic, tmp_path):
    from uavrec.planning.online_closed_loop import run_closed_loop_mission
    from uavrec.planning.ppo import train_cfd

    case, cfg = synthetic
    cfg["online"].update(measure_every_s=4., measurement_noise_m_s=0.)
    cfg["uav"].update(max_duration_s=30., max_airspeed_m_s=25.)
    cfg["ppo"].update(
        enhanced=True, safety_shield=True, policy_width=32, n_steps=32, batch_size=16, n_epochs=1,
        short_steps=32, long_steps=32, control_dt_s=2., goal_radius_m=5.,
    )
    truth = CFDWind(WindSupport(case.points(), case.ground, cfg), case.y())

    class TinyPool:
        def truth(self, _):
            return truth
        def source(self, _, __):
            return truth

    m = dict(id="t/0", case=case.id, start=[40., 100., 60.], goal=[120., 100., 60.], noise_seed=7)
    missions = {"train_short": [m], "train": [m]}
    ckpt = train_cfd(cfg, TinyPool(), missions, tmp_path)
    assert ckpt.exists()
    from stable_baselines3 import PPO
    policy = PPO.load(ckpt, device="cpu")
    assert policy.observation_space.shape == (60,)
    rec = run_closed_loop_mission("online_ppo", m, truth, truth, cfg, policy=policy)
    assert rec["method"] == "online_ppo" and np.isfinite(rec["energy_J"])
