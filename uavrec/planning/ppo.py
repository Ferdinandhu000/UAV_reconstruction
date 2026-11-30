"""Train and evaluate the same SB3 policy with interchangeable wind sources."""

from collections import OrderedDict
from copy import deepcopy
from pathlib import Path
import time

import numpy as np
import torch
from stable_baselines3 import PPO

from ..data.wind_support import CFDWind, WindSupport
from ..wind.deeponet_data import (
    CaseFeatures,
    OnTheFlyGeometryCache,
    ReconstructedWind,
    geometry_cache,
    load_support_cache,
    task_scale,
)
from ..wind.history import flight_history
from .env import NavigationEnv
from .missions import sample_missions


class _LazySupport:
    """Delays building a large cKDTree until a query actually requires it."""

    def __init__(self, loader):
        self._loader = loader

    @property
    def ground(self):
        return self._loader().ground

    def neighbors(self, xyz):
        return self._loader().neighbors(xyz)


class CasePool:
    """Bounded case cache shared by the environments and wind-training stages."""

    def __init__(self, cases, cfg, cache_dir, device, support_cache_dir=None):
        self.cases = {case.id: case for case in cases}
        self.cfg, self.device, self.cache_dir = cfg, device, cache_dir
        self.support_cache_dir = Path(support_cache_dir) if support_cache_dir is not None else None
        self.geometry_cache_mode = cfg.get("deeponet", {}).get("geometry_cache_mode", "disk")
        self.active, self.models = OrderedDict(), {}

    def set_background(self, model, digest):
        self.background, self.background_hash = model, digest

    def item(self, case_id):
        if case_id not in self.active:
            case = self.cases[case_id]
            geometry = case.x(mmap_mode="r")
            self.active[case_id] = dict(geometry=geometry)
            if len(self.active) > self.cfg["ppo"]["case_cache_size"]:
                previous_id, _ = self.active.popitem(last=False)
                previous = self.cases[previous_id]
                previous.release()
                previous.__dict__.pop("ground", None)
        self.active.move_to_end(case_id)
        return self.active[case_id]

    def support(self, case_id):
        item = self.item(case_id)
        if "support" not in item:
            case = self.cases[case_id]
            item["support"] = WindSupport(item["geometry"][:, :3], case.ground, self.cfg)
        return item["support"]

    def truth(self, case_id):
        item = self.item(case_id)
        if "truth" not in item:
            item["truth"] = CFDWind(self.support(case_id), self.cases[case_id].y(mmap_mode="r"), task_scale(self.cfg))
        return item["truth"]

    def features(self, case_id):
        item = self.item(case_id)
        if "features" not in item:
            if self.geometry_cache_mode == "on_the_fly":
                cache = OnTheFlyGeometryCache(self.background, item["geometry"], self.cfg, self.device)
            elif self.geometry_cache_mode == "disk":
                cache = geometry_cache(self.background, self.cases[case_id], self.cfg,
                                       self.device, self.cache_dir, self.background_hash)
            else:
                raise ValueError(f"unknown deeponet.geometry_cache_mode: {self.geometry_cache_mode!r}")
            sup_cache = None
            if self.support_cache_dir is not None:
                sc_path = self.support_cache_dir / f"{case_id}.npz"
                if sc_path.is_file():
                    sup_cache = load_support_cache(sc_path)
            sup = _LazySupport(lambda cid=case_id: self.support(cid)) if sup_cache is not None else self.support(case_id)
            item["features"] = CaseFeatures(item["geometry"], cache, sup, self.cfg, self.device, support_cache=sup_cache)
        return item["features"]

    def source(self, case_id, source):
        if source == "cfd":
            return self.truth(case_id)
        item = self.item(case_id)
        if source not in item:
            item[source] = ReconstructedWind(self.models[source], self.features(case_id))
        return item[source]

    def clear(self):
        self.active.clear()
        for case in self.cases.values():
            case.release()
            case.__dict__.pop("ground", None)


def mission_manifest(cases_by_split, cfg):
    settings = cfg["ppo"]
    results = {}
    for split_index, (split, cases) in enumerate(cases_by_split.items()):
        count = settings[f"{split}_missions"] if split in ("train", "validation") else settings["test_missions"]
        variants = ("short", "long") if split == "train" else ("long",)
        for variant_index, variant in enumerate(variants):
            group = "train_short" if variant == "short" else split
            results[group] = []
            config = deepcopy(cfg) if variant == "short" else cfg
            if variant == "short":
                minimum, maximum = settings["short_distances_m"]
                config["mission"].update(min_distance_m=minimum, max_distance_m=maximum)
            for case_index, case in enumerate(cases):
                sequence = np.random.SeedSequence([cfg["train"]["seed"], split_index, variant_index, case_index])
                rng = np.random.default_rng(sequence)
                seed = int(rng.integers(2**32))
                for mission in sample_missions(case, config, count, seed):
                    mission.update(case=case.id, id=f"{group}/{case.id}/{mission['mission']}",
                                   noise_seed=int(rng.integers(2**32)))
                    results[group].append(mission)
                case.release()
                case.__dict__.pop("ground", None)
    return results


def environment(cfg, pool, missions, sources):
    by_case = {}
    for index, mission in enumerate(missions):
        by_case.setdefault(mission["case"], []).append(index)
    blocks = list(by_case.values())
    order = None

    def episode(rng, group, source):
        nonlocal order
        if group % len(missions) == 0 and source == sources[0]:
            order = np.concatenate([rng.permutation(blocks[index]) for index in rng.permutation(len(blocks))])
        mission = missions[order[group % len(missions)]]
        key = mission["case"]
        return mission, pool.truth(key), pool.source(key, source)

    return NavigationEnv(cfg, episode, sources)


def _lr_schedule(initial_lr, min_ratio=0.15):
    """Linear decay learning-rate schedule down to `min_ratio * initial_lr`."""
    base = float(initial_lr)
    ratio = float(min_ratio)
    return lambda progress: base * (ratio + (1.0 - ratio) * float(progress))


def _align_env_cfg_for_policy(cfg, policy):
    """Match NavigationEnv observation & shield mode to an existing PPO policy's obs shape."""
    aligned = deepcopy(cfg)
    obs_dim = int(policy.observation_space.shape[0])
    enhanced = obs_dim == 60
    aligned["ppo"]["enhanced"] = enhanced
    aligned["ppo"]["safety_shield"] = enhanced and bool(cfg["ppo"].get("safety_shield", True))
    return aligned


def rollout(policy, cfg, pool, mission, source):
    key = mission["case"]
    start = time.perf_counter()
    env_cfg = _align_env_cfg_for_policy(cfg, policy)
    env = NavigationEnv(env_cfg, lambda *_: (mission, pool.truth(key), pool.source(key, source)), (source,))
    obs, _ = env.reset(seed=mission["noise_seed"])
    while True:
        action, _ = policy.predict(obs, deterministic=True)
        obs, _, terminated, truncated, info = env.step(action)
        if terminated or truncated:
            return (dict(mission=mission["id"], case=key, source=source,
                         wall_seconds=time.perf_counter() - start, **info),
                    flight_history(env.records), np.asarray(env.trajectory))


def train_cfd(cfg, pool, missions, out):
    settings = cfg["ppo"]
    short = environment(cfg, pool, missions["train_short"], ("cfd",))
    if settings.get("enhanced", False):
        width = int(settings["policy_width"])
        model = PPO(
            "MlpPolicy", short, device="cpu", seed=cfg["train"]["seed"],
            n_steps=settings["n_steps"], batch_size=settings["batch_size"], n_epochs=settings["n_epochs"],
            gamma=settings["gamma"], gae_lambda=settings.get("gae_lambda", 0.95),
            clip_range=settings.get("clip_range", 0.2), ent_coef=settings.get("ent_coef", 0.005),
            target_kl=settings.get("target_kl", 0.03),
            learning_rate=_lr_schedule(settings["learning_rate"]),
            policy_kwargs=dict(net_arch=dict(pi=[width, width], vf=[width, width]), activation_fn=torch.nn.SiLU),
            verbose=1,
        )
    else:
        model = PPO("MlpPolicy", short, device="cpu", seed=cfg["train"]["seed"],
                    n_steps=settings["n_steps"], batch_size=settings["batch_size"], n_epochs=settings["n_epochs"],
                    gamma=settings["gamma"], learning_rate=settings["learning_rate"],
                    policy_kwargs=dict(net_arch=[settings["policy_width"]] * 2), verbose=1)
    model.learn(settings["short_steps"])
    model.set_env(environment(cfg, pool, missions["train"], ("cfd",)))
    model.get_env().seed(cfg["train"]["seed"] + 1)
    model.learn(settings["long_steps"], reset_num_timesteps=False)
    target = out / "cfd_ppo.zip"
    model.save(target)
    return target


def adapt_shared(cfg, pool, missions, cfd_path, out):
    settings = cfg["ppo"]
    sources = ("set", "time")
    base_model = PPO.load(cfd_path, device="cpu")
    env_cfg = _align_env_cfg_for_policy(cfg, base_model)
    env = environment(env_cfg, pool, missions["train"], sources)
    model = PPO.load(cfd_path, env=env, device="cpu", learning_rate=settings["adapt_learning_rate"],
                     seed=cfg["train"]["seed"] + 2)
    for group in model.policy.optimizer.param_groups:
        group["lr"] = settings["adapt_learning_rate"]
    if env_cfg["ppo"]["enhanced"]:
        model.ent_coef = float(settings.get("adapt_ent_coef", 0.001))
        model.target_kl = settings.get("target_kl", 0.03)
    target = out / "shared_ppo.zip"
    count = int(np.ceil(settings["adapt_steps"] / settings["n_steps"]))
    checks = np.array_split(np.arange(count), min(count, settings["selection_checks"]))
    best, history = None, []
    for chunk in checks:
        before = model.num_timesteps
        model.learn(len(chunk) * settings["n_steps"], reset_num_timesteps=False)
        if model.num_timesteps <= before:
            raise RuntimeError("PPO adaptation did not perform any environment steps")
        rows = [rollout(model, cfg, pool, mission, source)[0] for mission in missions["validation"] for source in sources]
        successes = [row["energy_J"] for row in rows if row["arrived"]]
        mean_energy = float(np.mean(successes)) if successes else None
        score = (len(successes) / len(rows), -mean_energy if mean_energy is not None else -np.inf)
        selected = best is None or score > best
        if selected:
            model.save(target)
            best = score
        history.append(dict(steps=int(model.num_timesteps), feasible_arrival_rate=score[0],
                            feasible_mean_energy_J=mean_energy, selected=selected, missions=rows))
    return target, history
