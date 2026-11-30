"""Shared wind-conditioned navigation environment (world xyz, z-up)."""

import time

import gymnasium as gym
import numpy as np

from ..wind.history import flight_history
from .energy import power
from .grid import vec_world_to_local


def bounded(vector, maximum):
    return vector * min(1., maximum / max(np.linalg.norm(vector), 1e-12))


class NavigationEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, cfg, episode, sources):
        super().__init__()
        self.cfg, self.episode, self.sources = cfg, episode, tuple(sources)
        self.settings = cfg["ppo"]
        self.enhanced = bool(self.settings.get("enhanced", False))
        self.safety_shield = bool(self.settings.get("safety_shield", self.enhanced))
        self.action_space = gym.spaces.Box(-1., 1., (3,), dtype=np.float32)
        obs_dim = 60 if self.enhanced else 37
        self.observation_space = gym.spaces.Box(-5., 5., (obs_dim,), dtype=np.float32)
        self.episode_index = 0
        self.done = True
        self._last_wind_est = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self.episode_index = 0
        source = self.sources[self.episode_index % len(self.sources)]
        mission, self.truth, self.wind = self.episode(self.np_random, self.episode_index // len(self.sources), source)
        self.episode_index += 1
        self.position, self.goal = (np.array(mission[key], dtype=float) for key in ("start", "goal"))
        self.velocity = np.zeros(3)
        self.elapsed = self.energy = self.distance = self.latency = 0.
        self.reference_distance = max(1., float(np.linalg.norm(self.goal - self.position)))
        self.next_measure = float(self.cfg["online"]["measure_every_s"])
        self.measure_rng = np.random.default_rng(mission["noise_seed"])
        self.records = []
        self.invalid_probes = 0
        self.history = flight_history(self.records)
        self.trajectory = [np.r_[0., self.position, self.velocity]]
        self.max_air = self.max_thrust = 0.
        self.min_agl = float(self.clearance(self.position[None])[0])
        self.done = False
        self._last_wind_est = None
        return self.observe(), {}

    def clearance(self, xyz):
        ground = self.truth.support.ground(xyz[:, 0], xyz[:, 1])
        return xyz[:, 2] - ground

    def frame(self):
        horizontal = self.goal[:2] - self.position[:2]
        forward = horizontal / np.linalg.norm(horizontal) if np.linalg.norm(horizontal) > 1e-8 else np.array([1., 0.])
        return np.array([[*forward, 0.], [-forward[1], forward[0], 0.], [0., 0., 1.]])

    def observe(self):
        started = time.perf_counter()
        settings = self.settings
        frame = self.frame()
        forward, side, vertical = frame * np.array(settings["probe_offsets_m"])[:, None]
        xyz = self.position + np.array([np.zeros(3), forward, side, -side, vertical, -vertical])
        constraints = self.cfg["constraints"]
        min_agl = max(constraints["clearance_m"] or 0., constraints["agl_min_m"] or 0.)
        max_agl = constraints["agl_max_m"] if constraints["agl_max_m"] is not None else 250.0
        agl_now = float(self.clearance(self.position[None])[0])
        if self.enhanced:
            target_agl = float(np.clip(agl_now if np.isfinite(agl_now) else 80.0, min_agl + 15.0, max_agl - 15.0))
            mid_fwd, far_fwd, mid_lat = (float(v) for v in settings.get("far_probe_offsets_m", (180.0, 360.0, 120.0)))
            far_xy = np.array([
                self.position + mid_fwd * frame[0],
                self.position + far_fwd * frame[0],
                self.position + mid_fwd * frame[0] + mid_lat * frame[1],
                self.position + mid_fwd * frame[0] - mid_lat * frame[1],
            ], dtype=float)
            far_ground = self.truth.support.ground(far_xy[:, 0], far_xy[:, 1])
            far_xy[:, 2] = np.where(np.isfinite(far_ground), far_ground + target_agl, self.position[2])
            xyz = np.vstack((xyz, far_xy))
        agl = self.clearance(xyz)
        wind, valid = self.wind.query(xyz, self.history, self.elapsed)
        valid = valid & np.isfinite(agl) & (agl > 0)
        self.invalid_probes += int((~valid).sum())
        self._last_wind_est = wind[0].copy() if valid[0] else None
        wind = np.where(valid[:, None], wind, 0.)
        probe = np.column_stack((np.nan_to_num(agl, nan=0.) / settings["agl_scale_m"],
                                (wind @ frame.T) / settings["wind_scale_m_s"], valid))
        remaining = 1 - self.elapsed / self.cfg["uav"]["max_duration_s"]
        if self.enhanced:
            w_now = self._last_wind_est if self._last_wind_est is not None else np.zeros(3)
            max_air = float(self.cfg["uav"]["max_airspeed_m_s"])
            airspeed_margin = (max_air - float(np.linalg.norm(self.velocity - w_now))) / max(max_air, 1e-6)
            agl_span = max((max_agl - min_agl) if np.isfinite(max_agl) else 170.0, 1.0)
            agl_norm = ((agl_now - min_agl) / agl_span) if np.isfinite(agl_now) else 0.0
            goal_tailwind = float(np.dot(w_now, frame[0])) / settings["wind_scale_m_s"]
            obs = np.r_[(frame @ (self.goal - self.position)) / settings["goal_scale_m"],
                        (frame @ self.velocity) / settings["max_groundspeed_m_s"],
                        remaining, airspeed_margin, agl_norm, goal_tailwind, probe.ravel()]
        else:
            obs = np.r_[(frame @ (self.goal - self.position)) / settings["goal_scale_m"],
                        (frame @ self.velocity) / settings["max_groundspeed_m_s"], remaining, probe.ravel()]
        self.latency += time.perf_counter() - started
        return np.clip(obs, -5., 5.).astype(np.float32)

    def step(self, action):
        if self.done:
            raise RuntimeError("reset the environment before stepping")
        limits, settings = self.cfg["uav"], self.settings
        duration = min(settings["control_dt_s"], limits["max_duration_s"] - self.elapsed)
        action = np.asarray(action, dtype=float)
        if action.shape != (3,) or not np.isfinite(action).all():
            raise ValueError("expected three finite action components")
        command = self.frame().T @ bounded(np.clip(action, -1., 1.), 1.) * settings["max_groundspeed_m_s"]
        constraints = self.cfg["constraints"]
        minimum = max(constraints["clearance_m"] or 0., constraints["agl_min_m"] or 0.)
        maximum = constraints["agl_max_m"] if constraints["agl_max_m"] is not None else np.inf
        lower = constraints["asl_min_m"] if constraints["asl_min_m"] is not None else -np.inf
        if self.safety_shield and duration > 1e-8:
            # Guard using only known terrain DEM and causal estimated wind (never truth CFD wind).
            next_xy = self.position[:2] + command[:2] * duration
            g_next = float(self.truth.support.ground(next_xy[0], next_xy[1]))
            if np.isfinite(g_next):
                pred_agl = (self.position[2] + command[2] * duration) - g_next
                if pred_agl < minimum + 12.0:
                    command[2] = max(command[2], (g_next + minimum + 16.0 - self.position[2]) / duration)
                elif np.isfinite(maximum) and pred_agl > maximum - 12.0:
                    command[2] = min(command[2], (g_next + maximum - 16.0 - self.position[2]) / duration)
            else:
                agl_cur = float(self.clearance(self.position[None])[0])
                if np.isfinite(agl_cur) and agl_cur < minimum + 12.0:
                    command[2] = max(command[2], 3.0)
            if self._last_wind_est is not None:
                safe_air = float(limits["max_airspeed_m_s"]) * 0.90
                va = command - self._last_wind_est
                va_norm = float(np.linalg.norm(va))
                if va_norm > safe_air and va_norm > 1e-8:
                    command = self._last_wind_est + va * (safe_air / va_norm)
            command = bounded(command, settings["max_groundspeed_m_s"])
        acceleration = bounded((command - self.velocity) / duration, limits["max_acceleration_m_s2"])
        count = max(1, int(np.ceil(duration / settings["check_dt_s"])))
        times = np.linspace(0., duration, count + 1)
        interval = self.cfg["online"]["measure_every_s"]
        total = self.elapsed + duration
        measurements = np.arange(self.next_measure, total + 1e-9, interval)
        offsets = measurements - self.elapsed
        times = np.unique(np.round(np.r_[times, np.clip(offsets, 0, duration)], 10))
        xyz = self.position + times[:, None] * self.velocity + 0.5 * times[:, None] ** 2 * acceleration
        velocities = self.velocity + times[:, None] * acceleration
        wind, supported = self.truth.query(xyz)
        watt, thrust = power(vec_world_to_local(velocities), vec_world_to_local(acceleration), vec_world_to_local(wind))
        airspeed = np.linalg.norm(velocities - wind, axis=1)
        agl = self.clearance(xyz)
        distances = np.linalg.norm(xyz - self.goal, axis=1)
        last, reason = 0, None
        self.max_air = max(self.max_air, float(airspeed[0]))
        self.max_thrust = max(self.max_thrust, float(thrust[0]))
        for index in range(len(times)):
            if not np.isfinite(agl[index]) or xyz[index, 2] > self.truth.support.top:
                reason = "out_of_bounds"
            elif agl[index] < minimum or agl[index] > maximum or xyz[index, 2] < lower:
                reason = "terrain_clearance"
            elif not supported[index] or not np.isfinite(watt[index]) or watt[index] < 0:
                reason = "invalid_cfd"
            elif airspeed[index] > limits["max_airspeed_m_s"]:
                reason = "airspeed"
            elif thrust[index] > limits["max_thrust_N"]:
                reason = "thrust"
            if reason:
                if supported[index]:
                    self.max_air = max(self.max_air, float(airspeed[index]))
                    self.max_thrust = max(self.max_thrust, float(thrust[index]))
                break
            last = index
            if distances[index] <= settings["goal_radius_m"]:
                reason = "arrived"
                break
        executed = float(times[last])
        energy = float(np.dot(np.diff(times[:last + 1]), (watt[:last] + watt[1:last + 1]) / 2))
        distance = float(np.linalg.norm(np.diff(xyz[:last + 1], axis=0), axis=1).sum())
        for stamp in measurements[measurements <= self.elapsed + executed + 1e-9]:
            index = int(np.argmin(np.abs(times - (stamp - self.elapsed))))
            reading = wind[index] + self.measure_rng.normal(0., self.cfg["online"]["measurement_noise_m_s"], 3)
            self.records.append((xyz[index].copy(), reading, float(stamp)))
            self.next_measure = float(stamp + interval)
        if len(measurements):
            self.history = flight_history(self.records[-self.cfg["deeponet"]["history_limit"]:])
        self.trajectory.extend(np.column_stack((self.elapsed + times[1:last + 1], xyz[1:last + 1], velocities[1:last + 1])))
        self.elapsed += executed
        self.position, self.velocity = xyz[last], velocities[last]
        self.energy += energy
        self.distance += distance
        self.max_air = max(self.max_air, float(airspeed[:last + 1].max()))
        self.max_thrust = max(self.max_thrust, float(thrust[:last + 1].max()))
        if np.isfinite(agl[:last + 1]).any():
            self.min_agl = min(self.min_agl, float(np.nanmin(agl[:last + 1])))
        if reason is None and self.elapsed + 1e-8 >= limits["max_duration_s"]:
            reason = "timeout"
        arrived = reason == "arrived"
        truncated = reason == "timeout"
        terminated = reason is not None and not truncated
        self.done = terminated or truncated
        reference_time = self.reference_distance / settings["max_groundspeed_m_s"]
        reward = (settings["reward_progress"] * (distances[0] - distances[last]) / self.reference_distance
                  - settings["reward_energy"] * energy / (settings["reference_power_w"] * reference_time)
                  - settings["reward_time"] * executed / reference_time)
        if self.enhanced and settings.get("reward_safety_margin", 0.0) > 0.0:
            air_ratio = float(airspeed[:last + 1].max()) / max(limits["max_airspeed_m_s"], 1e-6)
            air_pen = max(0.0, (air_ratio - 0.85) / 0.15) ** 2
            thrust_ratio = float(thrust[:last + 1].max()) / max(limits["max_thrust_N"], 1e-6)
            thrust_pen = max(0.0, (thrust_ratio - 0.85) / 0.15) ** 2
            agl_slice = agl[:last + 1]
            low_pen = 0.0
            high_pen = 0.0
            if np.isfinite(agl_slice).any():
                low_pen = max(0.0, (minimum + 10.0 - float(np.nanmin(agl_slice))) / 10.0) ** 2
                if np.isfinite(maximum):
                    high_pen = max(0.0, (float(np.nanmax(agl_slice)) - (maximum - 10.0)) / 10.0) ** 2
            acc_pen = float(np.linalg.norm(acceleration) / max(limits["max_acceleration_m_s2"], 1e-6)) ** 2
            reward -= (
                settings.get("reward_safety_margin", 0.5) * (air_pen + thrust_pen + low_pen + high_pen)
                + settings.get("reward_smoothness", 0.03) * acc_pen
            ) * (executed / max(reference_time, 1e-6))
        if self.done:
            reward += settings["reward_arrival"] if arrived else -settings["reward_failure"]
        obs = self.observe() if not terminated else np.zeros(self.observation_space.shape, dtype=np.float32)
        info = dict(arrived=arrived, reason=reason, duration_s=self.elapsed, energy_J=self.energy,
                    distance_m=self.distance, min_agl_m=self.min_agl, max_airspeed_m_s=self.max_air,
                    max_thrust_N=self.max_thrust, observation_seconds=self.latency, observations=len(self.records),
                    invalid_probes=self.invalid_probes)
        return obs, float(reward), terminated, truncated, info
