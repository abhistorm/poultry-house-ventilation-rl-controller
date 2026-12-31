import unittest

import numpy as np

from poultry_rl.baselines import action_index
from poultry_rl.environment import (ACTIONS, PoultryHouseEnv, bird_mass_kg,
                                    target_temp_c)
from poultry_rl.weather import generate_weather, wet_bulb_approx


def fresh(regime="warm", seed=1, age=28.0):
    env = PoultryHouseEnv(regime=regime, seed=seed, start_age_days=age)
    env.reset(seed, start_age_days=age)
    return env


class TestWeather(unittest.TestCase):
    def test_known_regimes_generate(self):
        for regime in ("mild", "warm", "cold", "humid_monsoon",
                       "severe_heatwave"):
            w = generate_weather(regime, 96, 0.25, np.random.default_rng(0))
            self.assertEqual(len(w), 96)

    def test_unknown_regime_raises(self):
        with self.assertRaises(ValueError):
            generate_weather("tropical", 10, 0.25, np.random.default_rng(0))

    def test_heatwave_hotter_than_mild(self):
        rng = np.random.default_rng(3)
        hot = generate_weather("severe_heatwave", 672, 0.25, rng)
        mild = generate_weather("mild", 672, 0.25, np.random.default_rng(3))
        self.assertGreater(hot.temp_c.mean(), mild.temp_c.mean() + 8)

    def test_diurnal_peak_afternoon(self):
        w = generate_weather("warm", 96, 0.25, np.random.default_rng(0))
        self.assertGreater(w.temp_c[56:64].mean(), w.temp_c[8:16].mean())

    def test_rh_clipped(self):
        w = generate_weather("humid_monsoon", 672, 0.25,
                             np.random.default_rng(1))
        self.assertTrue(np.all((w.rh_pct >= 15) & (w.rh_pct <= 100)))

    def test_wet_bulb_below_dry_bulb(self):
        self.assertLess(wet_bulb_approx(35.0, 40.0), 35.0)
        self.assertAlmostEqual(wet_bulb_approx(30.0, 100.0), 30.0)

    def test_weather_deterministic(self):
        a = generate_weather("warm", 50, 0.25, np.random.default_rng(7))
        b = generate_weather("warm", 50, 0.25, np.random.default_rng(7))
        np.testing.assert_array_equal(a.temp_c, b.temp_c)


class TestBirdModel(unittest.TestCase):
    def test_target_declines_with_age(self):
        self.assertGreater(target_temp_c(1), target_temp_c(21))
        self.assertGreater(target_temp_c(21), target_temp_c(42))

    def test_target_endpoints(self):
        self.assertAlmostEqual(target_temp_c(1), 33.0)
        self.assertAlmostEqual(target_temp_c(42), 24.0)

    def test_target_clamped(self):
        self.assertEqual(target_temp_c(0), target_temp_c(1))
        self.assertEqual(target_temp_c(90), target_temp_c(42))

    def test_mass_grows(self):
        self.assertLess(bird_mass_kg(1), bird_mass_kg(21))
        self.assertLess(bird_mass_kg(21), bird_mass_kg(42))
        self.assertGreater(bird_mass_kg(42), 1.8)


class TestDynamics(unittest.TestCase):
    def test_episode_length(self):
        env = fresh()
        self.assertEqual(env.n_steps, 672)

    def test_heater_warms(self):
        hot, cold = fresh(), fresh()
        for _ in range(8):
            hot.step(action_index(0, 0, 1))
            cold.step(action_index(0, 0, 0))
        self.assertGreater(hot.temp_c, cold.temp_c + 2)

    def test_fans_flush_ammonia(self):
        vented, sealed = fresh(), fresh()
        for _ in range(16):
            vented.step(action_index(3, 0, 0))
            sealed.step(action_index(0, 0, 0))
        self.assertLess(vented.nh3_ppm, sealed.nh3_ppm)

    def test_sealed_house_gas_builds(self):
        env = fresh(age=35.0)
        start = env.nh3_ppm
        for _ in range(48):
            env.step(action_index(0, 0, 0))
        self.assertGreater(env.nh3_ppm, start + 5)

    def test_pad_cools_in_dry_heat(self):
        pad, nopad = fresh("severe_heatwave", age=35.0), \
            fresh("severe_heatwave", age=35.0)
        pad.t = nopad.t = 56  # afternoon
        pad.temp_c = nopad.temp_c = 36.0
        for _ in range(8):
            pad.step(action_index(3, 1, 0))
            nopad.step(action_index(3, 0, 0))
        self.assertLess(pad.temp_c, nopad.temp_c - 1)

    def test_pad_raises_humidity(self):
        pad, nopad = fresh("warm", age=35.0), fresh("warm", age=35.0)
        pad.t = nopad.t = 56
        for _ in range(8):
            pad.step(action_index(3, 1, 0))
            nopad.step(action_index(3, 0, 0))
        self.assertGreater(pad.rh_pct, nopad.rh_pct)

    def test_energy_accumulates_by_power(self):
        env = fresh()
        _o, _r, _d, info = env.step(action_index(3, 1, 0))
        self.assertAlmostEqual(info["power_kw"], 12.5)
        self.assertAlmostEqual(env.total_energy_kwh, 12.5 * 0.25)

    def test_idle_uses_no_energy(self):
        env = fresh()
        env.step(action_index(0, 0, 0))
        self.assertEqual(env.total_energy_kwh, 0.0)

    def test_age_advances(self):
        env = fresh(age=10.0)
        for _ in range(96):
            env.step(0)
        self.assertAlmostEqual(env.age_days, 11.0, places=6)

    def test_invalid_action_raises(self):
        with self.assertRaises(ValueError):
            fresh().step(len(ACTIONS))

    def test_step_after_done_raises(self):
        env = PoultryHouseEnv(regime="mild", seed=0, episode_days=0.25,
                              start_age_days=20.0)
        env.reset(0, start_age_days=20.0)
        done = False
        while not done:
            _o, _r, done, _i = env.step(1)
        with self.assertRaises(RuntimeError):
            env.step(1)

    def test_clone_is_independent(self):
        env = fresh()
        twin = env.clone()
        twin.step(action_index(0, 0, 1))
        self.assertEqual(env.t, 0)
        self.assertNotEqual(env.temp_c, twin.temp_c)

    def test_determinism_same_seed_actions(self):
        a, b = fresh(seed=5), fresh(seed=5)
        for i in range(100):
            a.step(i % len(ACTIONS)); b.step(i % len(ACTIONS))
        self.assertAlmostEqual(a.temp_c, b.temp_c)
        self.assertAlmostEqual(a.nh3_ppm, b.nh3_ppm)

    def test_reward_negative_and_parts_present(self):
        env = fresh()
        _o, reward, _d, info = env.step(3)
        self.assertLessEqual(reward, 0.0)
        for key in ("comfort_penalty", "energy_penalty", "nh3_penalty"):
            self.assertIn(key, info)

    def test_thi_rises_with_humidity(self):
        env = fresh()
        env.temp_c, env.rh_pct = 32.0, 40.0
        dry = env.thi
        env.rh_pct = 90.0
        self.assertGreater(env.thi, dry)

    def test_observation_fields(self):
        obs = fresh().observation()
        for key in ("temp_c", "rh_pct", "nh3_ppm", "co2_ppm", "age_days",
                    "target_c", "outside_temp_c", "hour_of_day"):
            self.assertIn(key, obs)


if __name__ == "__main__":
    unittest.main()
