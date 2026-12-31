import unittest

import numpy as np

from poultry_rl.agent import (N_STATES, DoubleQLearningAgent, discretise,
                              state_index)
from poultry_rl.baselines import (FixedScheduleController,
                                  OracleLookaheadController,
                                  ThresholdThermostatController, action_index)
from poultry_rl.environment import ACTIONS, PoultryHouseEnv
from poultry_rl.metrics import aggregate, run_episode


def obs(**overrides):
    base = {"temp_c": 26.0, "rh_pct": 60.0, "nh3_ppm": 10.0,
            "co2_ppm": 1500.0, "age_days": 28.0, "target_c": 26.0,
            "temp_deviation": 0.0, "thi": 75.0, "outside_temp_c": 28.0,
            "outside_rh_pct": 55.0, "hour_of_day": 12.0, "step": 0}
    base.update(overrides)
    return base


class TestDiscretisation(unittest.TestCase):
    def test_state_dims(self):
        self.assertEqual(len(discretise(obs())), 6)
        self.assertEqual(N_STATES, 9 * 3 * 4 * 3 * 3 * 2)

    def test_hotter_deviation_higher_bin(self):
        self.assertGreater(discretise(obs(temp_deviation=6.0))[0],
                           discretise(obs(temp_deviation=-6.0))[0])

    def test_day_night_bin(self):
        self.assertEqual(discretise(obs(hour_of_day=12.0))[5], 1)
        self.assertEqual(discretise(obs(hour_of_day=2.0))[5], 0)

    def test_state_index_unique_and_bounded(self):
        idx = state_index(discretise(obs()))
        self.assertTrue(0 <= idx < N_STATES)
        self.assertNotEqual(idx, state_index(discretise(
            obs(temp_deviation=6.0))))

    def test_state_index_rejects_out_of_range(self):
        with self.assertRaises(ValueError):
            state_index((99, 0, 0, 0, 0, 0))


class TestAgent(unittest.TestCase):
    def test_q_tables_shape(self):
        agent = DoubleQLearningAgent()
        self.assertEqual(agent.q_a.shape, (N_STATES, len(ACTIONS)))

    def test_update_changes_value_toward_reward(self):
        agent = DoubleQLearningAgent(alpha=0.5, epsilon=0.0, seed=0)
        s = state_index(discretise(obs()))
        before = agent.q_mean[s, 2]
        agent.update(obs(), 2, 10.0, obs(), done=True)
        self.assertGreater(agent.q_mean[s, 2], before)

    def test_terminal_update_ignores_bootstrap(self):
        agent = DoubleQLearningAgent(alpha=1.0, epsilon=0.0, seed=0)
        agent.q_a[:] = 100.0; agent.q_b[:] = 100.0
        agent.update(obs(), 1, -5.0, obs(), done=True)
        s = state_index(discretise(obs()))
        self.assertIn(-5.0, (agent.q_a[s, 1], agent.q_b[s, 1]))

    def test_greedy_picks_best_known_action(self):
        agent = DoubleQLearningAgent(epsilon=0.0, seed=0)
        s = state_index(discretise(obs()))
        agent.q_a[s, 4] = 5.0; agent.q_b[s, 4] = 5.0
        self.assertEqual(agent.greedy_action(obs()), 4)

    def test_epsilon_decays_to_floor(self):
        agent = DoubleQLearningAgent(epsilon=1.0, epsilon_min=0.03,
                                     epsilon_decay=0.5)
        for _ in range(20):
            agent.decay_epsilon()
        self.assertEqual(agent.epsilon, 0.03)

    def test_exploration_uses_valid_actions(self):
        agent = DoubleQLearningAgent(epsilon=1.0, seed=1)
        for _ in range(50):
            self.assertIn(agent.act(obs()), range(len(ACTIONS)))

    def test_prior_is_pessimistic(self):
        agent = DoubleQLearningAgent(seed=0)
        self.assertLess(agent.q_a.max(), 0.0)

    def test_prior_prefers_cooling_when_hot(self):
        agent = DoubleQLearningAgent(epsilon=0.0, seed=0)
        fan, pad, heater = ACTIONS[agent.greedy_action(
            obs(temp_deviation=6.0, nh3_ppm=5.0))]
        self.assertEqual((fan, heater), (3, 0))

    def test_prior_prefers_heater_when_cold(self):
        agent = DoubleQLearningAgent(epsilon=0.0, seed=0)
        _fan, _pad, heater = ACTIONS[agent.greedy_action(
            obs(temp_deviation=-6.0, nh3_ppm=5.0))]
        self.assertEqual(heater, 1)

    def test_visited_fraction_grows(self):
        agent = DoubleQLearningAgent(seed=0)
        self.assertEqual(agent.visited_fraction(), 0.0)
        agent.update(obs(), 0, -1.0, obs(), done=False)
        self.assertGreater(agent.visited_fraction(), 0.0)


class TestBaselines(unittest.TestCase):
    def test_fixed_schedule_afternoon_full(self):
        c = FixedScheduleController()
        self.assertEqual(c.act(obs(hour_of_day=14.0)), action_index(3, 1, 0))
        self.assertEqual(c.act(obs(hour_of_day=2.0)), action_index(1, 0, 0))

    def test_fixed_schedule_ignores_sensors(self):
        c = FixedScheduleController()
        self.assertEqual(c.act(obs(hour_of_day=14.0, temp_deviation=-8.0)),
                         c.act(obs(hour_of_day=14.0, temp_deviation=8.0)))

    def test_thermostat_heats_when_cold(self):
        c = ThresholdThermostatController()
        fan, pad, heater = ACTIONS[c.act(obs(temp_deviation=-5.0,
                                             nh3_ppm=5.0))]
        self.assertEqual(heater, 1)

    def test_thermostat_pads_when_hot_and_dry(self):
        c = ThresholdThermostatController()
        self.assertEqual(c.act(obs(temp_deviation=4.0, rh_pct=50.0)),
                         action_index(3, 1, 0))

    def test_thermostat_avoids_pad_when_saturated(self):
        c = ThresholdThermostatController()
        _fan, pad, _heater = ACTIONS[c.act(obs(temp_deviation=4.0,
                                               rh_pct=95.0))]
        self.assertEqual(pad, 0)

    def test_thermostat_ventilates_for_ammonia_in_band(self):
        c = ThresholdThermostatController()
        fan, _pad, _heater = ACTIONS[c.act(obs(temp_deviation=0.0,
                                               nh3_ppm=45.0))]
        self.assertGreaterEqual(fan, 2)

    def test_oracle_without_env_falls_back(self):
        oracle = OracleLookaheadController()
        self.assertIn(oracle.act(obs()), range(len(ACTIONS)))

    def test_oracle_beats_fixed_on_warm_episode(self):
        oracle = run_episode(OracleLookaheadController(), "warm", 10000,
                             start_age_days=28.0)
        fixed = run_episode(FixedScheduleController(), "warm", 10000,
                            start_age_days=28.0)
        self.assertGreater(oracle["total_reward"], fixed["total_reward"])

    def test_thermostat_beats_fixed_comfort_cold(self):
        therm = run_episode(ThresholdThermostatController(), "cold", 10000,
                            start_age_days=10.0)
        fixed = run_episode(FixedScheduleController(), "cold", 10000,
                            start_age_days=10.0)
        self.assertGreater(therm["comfort_band_pct"],
                           fixed["comfort_band_pct"])


class TestMetrics(unittest.TestCase):
    def test_run_episode_metric_ranges(self):
        r = run_episode(ThresholdThermostatController(), "mild", 3,
                        start_age_days=20.0)
        self.assertTrue(0 <= r["comfort_band_pct"] <= 100)
        self.assertGreater(r["energy_kwh"], 0)
        self.assertLessEqual(r["heat_stress_hours"], 168)

    def test_run_episode_deterministic(self):
        a = run_episode(FixedScheduleController(), "warm", 9,
                        start_age_days=20.0)
        b = run_episode(FixedScheduleController(), "warm", 9,
                        start_age_days=20.0)
        self.assertEqual(a, b)

    def test_aggregate_means(self):
        eps = [run_episode(FixedScheduleController(), "mild", s,
                           start_age_days=20.0) for s in (1, 2)]
        agg = aggregate(eps)
        self.assertEqual(agg["n_episodes"], 2)
        self.assertAlmostEqual(
            agg["energy_kwh"],
            np.mean([e["energy_kwh"] for e in eps]))


if __name__ == "__main__":
    unittest.main()
