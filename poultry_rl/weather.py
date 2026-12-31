"""Synthetic outside-weather regimes (diurnal cycle + noise + heatwaves).

All weather here is simulated for controller comparison. It is not measured
farm data and no result in this repository is validated on a real farm.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

REGIMES = {
    # name: (mean_temp_c, diurnal_amplitude_c, mean_rh_pct, rh_amplitude, noise_sd)
    "mild": (22.0, 5.0, 60.0, 15.0, 0.7),
    "warm": (27.5, 5.5, 55.0, 15.0, 0.8),
    "cold": (14.0, 5.0, 70.0, 10.0, 0.7),
    "humid_monsoon": (27.0, 3.0, 86.0, 8.0, 0.6),
    # Never used in training: the honest generalisation stress test.
    "severe_heatwave": (35.0, 5.0, 35.0, 12.0, 0.9),
}
TRAIN_REGIMES = ("mild", "warm", "cold", "humid_monsoon")
UNTRAINED_REGIME = "severe_heatwave"


@dataclass
class WeatherSeries:
    temp_c: np.ndarray
    rh_pct: np.ndarray
    regime: str

    def __len__(self) -> int:
        return len(self.temp_c)


def generate_weather(regime: str, n_steps: int, dt_hours: float,
                     rng: np.random.Generator) -> WeatherSeries:
    """Diurnal sine peaking at 15:00, RH anti-correlated, AR(1) noise."""
    if regime not in REGIMES:
        raise ValueError(f"unknown regime {regime!r}; choose from {sorted(REGIMES)}")
    mean_t, amp_t, mean_rh, amp_rh, noise_sd = REGIMES[regime]
    hours = np.arange(n_steps) * dt_hours
    phase = 2 * np.pi * (hours - 9.0) / 24.0  # max at 15:00, min at 03:00
    # Slow synoptic drift so consecutive days differ.
    drift = np.cumsum(rng.normal(0, 0.02, n_steps))
    drift -= np.linspace(0, drift[-1], n_steps)
    noise = np.zeros(n_steps)
    eps = rng.normal(0, noise_sd, n_steps)
    for i in range(1, n_steps):
        noise[i] = 0.85 * noise[i - 1] + eps[i]
    temp = mean_t + amp_t * np.sin(phase) + drift + noise
    rh = mean_rh - amp_rh * np.sin(phase) + rng.normal(0, 2.0, n_steps)
    return WeatherSeries(temp_c=temp, rh_pct=np.clip(rh, 15.0, 100.0), regime=regime)


def wet_bulb_approx(temp_c: float, rh_pct: float) -> float:
    """Crude wet-bulb approximation (deg C) for evaporative-pad physics."""
    depression = max(0.0, (100.0 - rh_pct)) / 5.0
    return temp_c - depression
