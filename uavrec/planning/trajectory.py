"""Piecewise linear acceleration, with exact integrated velocity/position."""
from dataclasses import dataclass
import numpy as np


@dataclass
class Trajectory:
    time_s: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray

    @property
    def duration(self):
        return float(self.time_s[-1])

    def sample(self, time_s):
        t = np.asarray(time_s, float).reshape(-1)
        i = np.clip(np.searchsorted(self.time_s, t, side="right")-1, 0, len(self.time_s)-2)
        h = (self.time_s[i+1]-self.time_s[i])[:, None]
        s = np.clip(t-self.time_s[i], 0, h[:, 0])[:, None]
        jerk = (self.acceleration[i+1]-self.acceleration[i])/h
        a = self.acceleration[i]+jerk*s
        v = self.velocity[i]+self.acceleration[i]*s+jerk*s*s/2
        p = self.position[i]+self.velocity[i]*s+self.acceleration[i]*s*s/2+jerk*s*s*s/6
        return p, v, a

    def arrays(self):
        return dict(time_s=self.time_s, position=self.position,
                    velocity=self.velocity, acceleration=self.acceleration)


def resample_path(path, spacing_m):
    path = np.asarray(path, float)
    d = np.linalg.norm(np.diff(path, axis=0), axis=1)
    path = path[np.r_[True, d > 1e-8]]
    if len(path) < 2:
        raise ValueError("start and goal must differ")
    distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
    q = np.linspace(0, distance[-1], max(3, int(np.ceil(distance[-1]/spacing_m))+1))
    return np.column_stack([np.interp(q, distance, path[:, k]) for k in range(3)])
