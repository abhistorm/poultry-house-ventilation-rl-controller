"""Poultry-house climate simulator (synthetic, first-principles style).

State (continuous): indoor temperature, relative humidity, ammonia (NH3),
CO2, bird age. Outside weather is a pre-generated series so controllers can
be compared on identical weather and an oracle can look ahead.

Action: one of 10 discrete (fan_stage, evaporative_pad, heater) combos.
Reward: negative weighted sum of comfort deviation, heat/cold stress,
air-quality exceedance, mortality-risk proxy and energy use (cost proxy).
"""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np

from .weather import WeatherSeries, generate_weather, wet_bulb_approx

# (fan_stage 0-3, pad_on, heater_on)
ACTIONS = (
    (0, 0, 0), (1, 0, 0), (2, 0, 0), (3, 0, 0),
    (1, 1, 0), (2, 1, 0), (3, 1, 0),
    (0, 0, 1), (1, 0, 1), (2, 0, 1),
)
FAN_ACH = (0.3, 1.5, 6.0, 16.0)          # air changes per hour
FAN_KW = (0.0, 2.2, 5.5, 11.0)
PAD_KW = 1.5
HEATER_KW = 45.0
NH3_LIMIT_PPM = 25.0
CO2_LIMIT_PPM = 3000.0


def target_temp_c(age_days: float) -> float:
    """Broiler comfort target: ~33 C at day 1 falling to ~24 C at day 42."""
    age = min(max(age_days, 1.0), 42.0)
    return 33.0 - (age - 1.0) * (9.0 / 41.0)


def bird_mass_kg(age_days: float) -> float:
    """Logistic-ish growth curve, ~0.04 kg chick to ~2.6 kg at day 42."""
    age = min(max(age_days, 0.0), 49.0)
    return 0.04 + 2.7 / (1.0 + np.exp(-(age - 30.0) / 8.5))


@dataclass
class PoultryHouseEnv:
    regime: str = "warm"
    seed: int = 0
    episode_days: float = 7.0
    dt_hours: float = 0.25
    n_birds: int = 20000
    start_age_days: float | None = None

    def __post_init__(self):
        self.n_steps = int(round(self.episode_days * 24 / self.dt_hours))
        self.reset(self.seed)

    # -- lifecycle ---------------------------------------------------------
    def reset(self, seed: int | None = None, start_age_days: float | None = None):
        rng = np.random.default_rng(self.seed if seed is None else seed)
        self.weather: WeatherSeries = generate_weather(
            self.regime, self.n_steps, self.dt_hours, rng)
        age = start_age_days if start_age_days is not None else self.start_age_days
        self.age_days = float(rng.uniform(2, 34) if age is None else age)
        target = target_temp_c(self.age_days)
        self.temp_c = target + float(rng.normal(0, 1.0))
        self.rh_pct = float(np.clip(rng.normal(62, 6), 35, 90))
        self.nh3_ppm = float(rng.uniform(6, 16))
        self.co2_ppm = float(rng.uniform(900, 1600))
        self.t = 0
        self.done = False
        self.total_energy_kwh = 0.0
        self.mortality_risk = 0.0  # cumulative proxy index, not a death count
        return self.observation()

    def clone(self) -> "PoultryHouseEnv":
        # Weather series is immutable during an episode: share it, copy scalars.
        twin = copy.copy(self)
        return twin

    # -- derived quantities --------------------------------------------------
    @property
    def hour_of_day(self) -> float:
        return (self.t * self.dt_hours) % 24.0

    @property
    def target_c(self) -> float:
        return target_temp_c(self.age_days)

    @property
    def temp_deviation(self) -> float:
        return self.temp_c - self.target_c

    @property
    def thi(self) -> float:
        """Temperature-humidity index (poultry form, deg-C based)."""
        return 0.8 * self.temp_c + (self.rh_pct / 100.0) * (self.temp_c - 14.4) + 46.4

    def observation(self) -> dict:
        i = min(self.t, self.n_steps - 1)
        return {
            "temp_c": self.temp_c, "rh_pct": self.rh_pct,
            "nh3_ppm": self.nh3_ppm, "co2_ppm": self.co2_ppm,
            "age_days": self.age_days, "target_c": self.target_c,
            "temp_deviation": self.temp_deviation, "thi": self.thi,
            "outside_temp_c": float(self.weather.temp_c[i]),
            "outside_rh_pct": float(self.weather.rh_pct[i]),
            "hour_of_day": self.hour_of_day, "step": self.t,
        }

    # -- dynamics ------------------------------------------------------------
    def step(self, action: int):
        if self.done:
            raise RuntimeError("episode finished; call reset()")
        if not 0 <= action < len(ACTIONS):
            raise ValueError(f"action {action} out of range")
        fan, pad, heater = ACTIONS[action]
        dt = self.dt_hours
        i = min(self.t, self.n_steps - 1)
        t_out = float(self.weather.temp_c[i])
        rh_out = float(self.weather.rh_pct[i])

        # Inlet air: evaporative pad cools toward wet bulb (needs airflow).
        t_inlet = t_out
        rh_inlet = rh_out
        if pad and fan > 0:
            twb = wet_bulb_approx(t_out, rh_out)
            t_inlet = t_out - 0.75 * max(0.0, t_out - twb)
            rh_inlet = min(95.0, rh_out + 28.0)

        ach = FAN_ACH[fan]
        exchange = 1.0 - np.exp(-ach * dt)  # fraction of house air replaced

        # Bird heat/moisture/gas loads grow with mass.
        mass = bird_mass_kg(self.age_days)
        heat_load_c_per_h = 0.38 * mass * (self.n_birds / 20000.0) * 2.2
        moisture_pct_per_h = 2.6 * mass
        nh3_gen_ppm_per_h = (2.0 + 9.0 * mass) * (1.0 + 0.03 * max(0.0, self.temp_c - 25))
        co2_gen_ppm_per_h = 420.0 * mass + 90.0

        # Temperature: ventilation exchange + bird heat + heater - envelope loss.
        self.temp_c += exchange * (t_inlet - self.temp_c)
        self.temp_c += heat_load_c_per_h * dt * (1.0 - 0.55 * exchange)
        if heater:
            self.temp_c += 8.0 * dt
        self.temp_c += 0.04 * dt * (t_out - self.temp_c)  # fabric conduction

        # Humidity: exchange toward inlet + bird moisture (pad already in inlet).
        self.rh_pct += exchange * (rh_inlet - self.rh_pct)
        self.rh_pct += moisture_pct_per_h * dt * (1.0 - exchange)
        if heater:
            self.rh_pct -= 1.5 * dt
        self.rh_pct = float(np.clip(self.rh_pct, 25.0, 98.0))

        # Gases: generation minus ventilation removal toward outside levels.
        self.nh3_ppm += nh3_gen_ppm_per_h * dt
        self.nh3_ppm += exchange * (2.0 - self.nh3_ppm)
        self.nh3_ppm = max(0.0, self.nh3_ppm)
        self.co2_ppm += co2_gen_ppm_per_h * dt
        self.co2_ppm += exchange * (420.0 - self.co2_ppm)
        self.co2_ppm = max(420.0, self.co2_ppm)

        power_kw = FAN_KW[fan] + PAD_KW * pad + HEATER_KW * heater
        energy_kwh = power_kw * dt
        self.total_energy_kwh += energy_kwh

        reward, parts = self._reward(energy_kwh)
        self.mortality_risk += parts["mortality_risk_step"]
        self.age_days += dt / 24.0
        self.t += 1
        self.done = self.t >= self.n_steps
        info = {**parts, "energy_kwh_step": energy_kwh, "power_kw": power_kw,
                "action_tuple": ACTIONS[action]}
        return self.observation(), reward, self.done, info

    def _reward(self, energy_kwh: float):
        dev = self.temp_deviation
        comfort = 0.08 * min(dev ** 2, 49.0)
        heat_stress = 0.28 * min(max(0.0, dev - 2.0) ** 2, 49.0)
        cold_stress = 0.20 * min(max(0.0, -dev - 2.0) ** 2, 49.0)
        # Severe heat stress on older/heavier birds drives mortality proxy.
        severity = max(0.0, self.thi - 84.0) * (0.4 + bird_mass_kg(self.age_days))
        mortality_step = 0.002 * severity ** 2
        nh3_pen = min(0.05 * max(0.0, self.nh3_ppm - NH3_LIMIT_PPM) ** 1.5, 3.0)
        co2_pen = 0.002 * max(0.0, self.co2_ppm - CO2_LIMIT_PPM)
        rh_pen = 0.004 * (max(0.0, self.rh_pct - 80.0) ** 2
                          + max(0.0, 45.0 - self.rh_pct) ** 2)
        energy_pen = 0.045 * energy_kwh  # energy-cost proxy weight
        reward = -(comfort + heat_stress + cold_stress
                   + 40.0 * min(mortality_step, 0.05)
                   + nh3_pen + co2_pen + rh_pen + energy_pen)
        parts = {"comfort_penalty": comfort, "heat_stress_penalty": heat_stress,
                 "cold_stress_penalty": cold_stress, "nh3_penalty": nh3_pen,
                 "co2_penalty": co2_pen, "rh_penalty": rh_pen,
                 "energy_penalty": energy_pen,
                 "mortality_risk_step": mortality_step}
        return float(reward), parts
