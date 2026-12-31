"""Episode rollout + metric aggregation."""
from __future__ import annotations

import numpy as np

from .environment import NH3_LIMIT_PPM, PoultryHouseEnv


def run_episode(controller, regime: str, seed: int,
                start_age_days: float | None = None,
                record_trace: bool = False) -> dict:
    env = PoultryHouseEnv(regime=regime, seed=seed,
                          start_age_days=start_age_days)
    obs = env.reset(seed, start_age_days=start_age_days)
    rewards, devs, temps, targets, outside = [], [], [], [], []
    comfort_steps = stress_steps = cold_steps = nh3_steps = 0
    done = False
    while not done:
        action = controller.act(obs, env)
        obs, reward, done, _info = env.step(action)
        rewards.append(reward)
        dev = obs["temp_deviation"]
        devs.append(dev); temps.append(obs["temp_c"])
        targets.append(obs["target_c"]); outside.append(obs["outside_temp_c"])
        comfort_steps += abs(dev) <= 2.0
        stress_steps += dev > 3.0
        cold_steps += dev < -3.0
        nh3_steps += obs["nh3_ppm"] > NH3_LIMIT_PPM
    n = len(rewards)
    result = {
        "total_reward": float(np.sum(rewards)),
        "comfort_band_pct": 100.0 * comfort_steps / n,
        "energy_kwh": float(env.total_energy_kwh),
        "heat_stress_hours": stress_steps * env.dt_hours,
        "cold_stress_hours": cold_steps * env.dt_hours,
        "nh3_exceedance_hours": nh3_steps * env.dt_hours,
        "mortality_risk_proxy": float(env.mortality_risk),
        "mean_abs_temp_deviation_c": float(np.mean(np.abs(devs))),
        "max_temp_c": float(np.max(temps)),
    }
    if record_trace:
        result["trace"] = {"temp_c": temps, "target_c": targets,
                           "outside_temp_c": outside, "deviation_c": devs}
    return result


METRIC_KEYS = ("total_reward", "comfort_band_pct", "energy_kwh",
               "heat_stress_hours", "cold_stress_hours",
               "nh3_exceedance_hours", "mortality_risk_proxy",
               "mean_abs_temp_deviation_c", "max_temp_c")


def aggregate(episodes: list[dict]) -> dict:
    """Mean +/- std across episodes for every metric."""
    out = {"n_episodes": len(episodes)}
    for key in METRIC_KEYS:
        values = np.array([e[key] for e in episodes], dtype=float)
        out[key] = float(values.mean())
        out[key + "_std"] = float(values.std())
    return out


def evaluate_controller(controller, regimes, seeds,
                        start_age_days: float | None = None) -> dict:
    return {regime: aggregate([run_episode(controller, regime, s,
                                            start_age_days=start_age_days)
                                for s in seeds])
            for regime in regimes}
