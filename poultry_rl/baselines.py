"""Non-learning controllers: fixed schedule, thermostat, oracle lookahead."""
from __future__ import annotations

from .environment import ACTIONS, PoultryHouseEnv

_ACTION_INDEX = {a: i for i, a in enumerate(ACTIONS)}


def action_index(fan: int, pad: int, heater: int) -> int:
    return _ACTION_INDEX[(fan, pad, heater)]


class FixedScheduleController:
    """Clock-only control: ignores every sensor, as many small farms run."""

    name = "fixed_schedule"

    def act(self, obs: dict, env: PoultryHouseEnv | None = None) -> int:
        hour = obs["hour_of_day"]
        if 11.0 <= hour < 17.0:
            return action_index(3, 1, 0)   # afternoon: full fans + pads
        if 7.0 <= hour < 11.0 or 17.0 <= hour < 21.0:
            return action_index(2, 0, 0)
        return action_index(1, 0, 0)       # night minimum ventilation


class ThresholdThermostatController:
    """Hand-tuned rule controller a good farm manager might program."""

    name = "threshold_thermostat"

    def act(self, obs: dict, env: PoultryHouseEnv | None = None) -> int:
        dev = obs["temp_deviation"]
        nh3 = obs["nh3_ppm"]
        rh = obs["rh_pct"]
        if dev > 3.0:
            return action_index(3, 1 if rh < 82 else 0, 0)
        if dev > 1.5:
            return action_index(3, 1 if rh < 78 else 0, 0)
        if dev > 0.5:
            return action_index(2, 0, 0)
        if dev < -3.0:
            return action_index(1 if nh3 > 25 else 0, 0, 1)
        if dev < -1.5:
            return action_index(1, 0, 1) if nh3 > 18 else action_index(0, 0, 1)
        # In band: ventilate only for air quality.
        if nh3 > 32 or obs["co2_ppm"] > 3200:
            return action_index(2, 0, 0)
        if nh3 > 22 or obs["co2_ppm"] > 2600:
            return action_index(1, 0, 0)
        return action_index(1, 0, 0) if obs["age_days"] > 21 else action_index(0, 0, 0)


class OracleLookaheadController:
    """Greedy lookahead with perfect weather knowledge (upper-bound proxy).

    Clones the simulator, tries every action, then follows the thermostat
    for the remaining horizon. Not deployable as-is: it reads the true
    future weather series inside the clone.
    """

    name = "oracle_lookahead"

    def __init__(self, horizon_steps: int = 6):
        self.horizon = horizon_steps
        self._fallback = ThresholdThermostatController()

    def act(self, obs: dict, env: PoultryHouseEnv | None = None) -> int:
        if env is None:
            return self._fallback.act(obs)
        best_action, best_value = 0, -float("inf")
        for action in range(len(ACTIONS)):
            sim = env.clone()
            total, discount = 0.0, 1.0
            next_obs, reward, done, _ = sim.step(action)
            total += reward
            for _ in range(self.horizon - 1):
                if done:
                    break
                discount *= 0.97
                next_obs, reward, done, _ = sim.step(self._fallback.act(next_obs))
                total += discount * reward
            if total > best_value:
                best_action, best_value = action, total
        return best_action


class RLController:
    """Adapter so the trained agent shares the baseline interface."""

    name = "double_q_learning"

    def __init__(self, agent):
        self.agent = agent

    def act(self, obs: dict, env: PoultryHouseEnv | None = None) -> int:
        return self.agent.greedy_action(obs)
