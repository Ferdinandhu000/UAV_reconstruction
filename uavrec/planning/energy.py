"""GeoWind power equations, integrated with explicit trajectory timestamps."""
import numpy as np
from scipy.integrate import trapezoid


def symbolic_power(v, a, wind):
    import casadi as ca
    va = v-wind
    drag = -0.5*1.18*0.16*ca.sqrt(ca.dot(va, va)+1e-9)*va
    thrust = 5*a-ca.DM([0, -5*9.81, 0])-drag
    norm = ca.sqrt(ca.dot(thrust, thrust)+1e-9)
    vc = ca.dot(va, thrust)/(norm+1e-9)
    induced = -0.5*vc+ca.sqrt((0.5*vc)**2+norm/(2*1.18*0.5)+1e-9)
    return ca.dot(thrust, va)+norm*induced+100*(norm/(5*9.81))**1.5, norm


def power(velocity, acceleration, wind):
    va = np.asarray(velocity)-np.asarray(wind)
    drag = -0.5*1.18*0.16*np.sqrt((va*va).sum(-1)+1e-9)[..., None]*va
    thrust = 5*np.asarray(acceleration)-np.array([0, -5*9.81, 0])-drag
    norm = np.sqrt((thrust*thrust).sum(-1)+1e-9)
    vc = (va*thrust).sum(-1)/(norm+1e-9)
    induced = -0.5*vc+np.sqrt((0.5*vc)**2+norm/(2*1.18*0.5)+1e-9)
    return (thrust*va).sum(-1)+norm*induced+100*(norm/(5*9.81))**1.5, norm


def evaluate(trajectory, wind_fun, start_s=0, end_s=None, sample_dt=0.5):
    end_s = trajectory.duration if end_s is None else float(end_s)
    ts = np.linspace(start_s, end_s, max(2, int(np.ceil((end_s-start_s)/sample_dt))+1))
    p, v, a = trajectory.sample(ts)
    wind = np.zeros_like(v) if wind_fun is None else np.asarray(wind_fun(p), float)
    watts, thrust = power(v, a, wind)
    energy = float(trapezoid(watts, ts))
    if not np.isfinite(energy) or (watts < 0).any():
        raise ValueError("invalid power/energy in model operating regime")
    return dict(energy_J=energy, duration_s=end_s-start_s,
                max_airspeed_m_s=float(np.linalg.norm(v-wind, axis=1).max()),
                max_thrust_N=float(thrust.max()),
                max_acceleration_m_s2=float(np.linalg.norm(a, axis=1).max()),
                distance_m=float(np.linalg.norm(np.diff(p, axis=0), axis=1).sum()))
