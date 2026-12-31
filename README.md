# Poultry House Ventilation RL Controller

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Tests](https://img.shields.io/badge/tests-54%20passing-brightgreen)
![Licence](https://img.shields.io/badge/licence-MIT-green)
![Data](https://img.shields.io/badge/data-synthetic%20simulation-orange)

Tabular **Double Q-learning from scratch** (no gym, sklearn or PyTorch) learns to run
the fans, evaporative cooling pads and heaters of a simulated broiler house, and is
benchmarked honestly against a fixed schedule, a hand-tuned threshold thermostat and
a perfect-weather oracle lookahead — including on a **severe heatwave regime it never
trained on**.

> **Honesty note:** everything here is a synthetic simulation. The physics is a
> first-principles-style approximation, weather is generated, and no result has been
> validated on a real farm. Energy figures are a cost proxy inside the simulator, not
> a tariff or financial forecast. The mortality number is a dimensionless risk proxy
> index, not a predicted death count.

## Why

Ventilation is the main lever a poultry farmer has over bird welfare and energy bills,
and it is usually run on timers or simple thermostats. This project asks a concrete
question: can a small tabular RL agent, trained only inside a simulator across several
weather regimes, match or beat a good thermostat — and what happens when the weather
turns into a heatwave outside its training distribution?

## What's inside

| Component | File | What it does |
|---|---|---|
| Weather regimes | `poultry_rl/weather.py` | Diurnal temperature/RH series for mild, warm, cold, humid monsoon and an untrained severe heatwave |
| Simulator | `poultry_rl/environment.py` | House climate dynamics: temperature, humidity, NH₃, CO₂, bird growth heat/gas loads, pad cooling, heaters, energy use |
| RL agent | `poultry_rl/agent.py` | Double Q-learning with discretised state, ε-greedy exploration, pessimistic prior initialisation |
| Baselines | `poultry_rl/baselines.py` | Fixed schedule, threshold thermostat, oracle lookahead (perfect weather knowledge) |
| Metrics | `poultry_rl/metrics.py` | Episode rollouts and per-regime aggregation |
| Pipeline / CLI | `poultry_rl/pipeline.py`, `poultry_rl/cli.py` | Training, held-out evaluation, `results.json` |
| Figures | `poultry_rl/plotting.py` | Trajectory, learning-curve and regime-comparison plots from run data |
| Tests | `tests/` | 54 unit tests: physics sanity, discretisation, agent updates, baseline behaviour, determinism |

## Simulator

Episodes are 7 days at 15-minute steps (672 steps), 20,000 birds starting at a random
age (2–34 days in training/evaluation).

**State (continuous):** indoor temperature, relative humidity, ammonia (ppm), CO₂
(ppm), bird age; outside temperature/RH and hour of day are observed. The comfort
target falls with age, from 33 °C at day 1 to 24 °C at day 42:

```
target(age) = 33 - (age - 1) * 9/41        [°C, age clamped to 1..42]
```

**Actions (10 discrete):** combinations of fan stage 0–3 (0.3 / 1.5 / 6 / 16 air
changes per hour), evaporative pad on/off and heater on/off, excluding nonsensical
combinations such as pad-without-fans or pad-plus-heater.

**Dynamics sketch:** each step a fraction `1 - exp(-ACH·Δt)` of house air is exchanged
with inlet air. Pads cool inlet air 75% of the way toward the wet-bulb temperature
(and raise its humidity); birds add sensible heat, moisture, NH₃ and CO₂ at rates
growing with body mass (logistic growth, ~0.04 kg chick to >1.8 kg at day 42); heaters
add heat and dry the air. Power draw is 0 / 2.2 / 5.5 / 11 kW by fan stage, 1.5 kW for
the pad pump and 45 kW for heating.

**Reward (per step, always ≤ 0):** negative weighted sum of

- quadratic comfort deviation from the age-dependent target (capped),
- extra heat-stress (`deviation > +2 °C`) and cold-stress (`< -2 °C`) penalties,
- NH₃ exceedance above 25 ppm and CO₂ exceedance above 3000 ppm,
- humidity outside 45–80% RH,
- a mortality-risk proxy that grows with temperature-humidity index above 84 and
  bird mass,
- energy use (0.045 per kWh — the in-simulator energy-cost proxy).

**Agent:** the continuous observation is discretised into
temperature-deviation (9) × RH (3) × NH₃ (4) × age group (3) × outside temperature (3)
× day/night (2) = **1,944 states** × 10 actions. Double Q-learning keeps two Q-tables,
each updated using the other's value estimate to reduce maximisation bias
(α = 0.10, γ = 0.95, ε from 1.0 decaying to 0.03). Because rewards are always
negative, zero-initialised tables make never-tried actions look best in novel states —
an early version of this agent learned to seal the house. Tables therefore start at a
pessimistic −40 with a small disclosed prior bonus for physically sensible actions
(fans/pads when hot, heater when cold, ventilation when ammonia is high); training
overwrites the prior wherever data exists.

**Training:** 1,600 episodes round-robin across mild / warm / cold / humid-monsoon
regimes (severe heatwave never seen), random start ages and weather seeds.
**Evaluation:** 12 held-out seeds per regime, identical weather and start ages for
every controller, greedy RL policy.

## Results (seed 42, held-out seeds, mean per 7-day episode)

Real measured numbers from `results.json`, regenerated by the command below.
Comfort band = within ±2 °C of the age-dependent target; heat/cold stress =
deviation beyond ±3 °C.

### mild
| Controller | Comfort band % | Energy kWh | Heat-stress h | Cold-stress h | NH₃ >25ppm h | Mortality-risk proxy | Reward |
|---|---:|---:|---:|---:|---:|---:|---:|
| Double Q-learning (RL) | 63.8 | 3877 | 1.1 | 24.9 | 4.4 | 0.045 | -517 |
| Fixed schedule | 7.2 | 987 | 0.1 | 148.0 | 0.0 | 0.000 | -6089 |
| Threshold thermostat | 79.8 | 2808 | 0.1 | 12.4 | 0.0 | 0.000 | -316 |
| Oracle lookahead | 89.1 | 2301 | 0.0 | 4.6 | 9.1 | 0.001 | -195 |

### warm
| Controller | Comfort band % | Energy kWh | Heat-stress h | Cold-stress h | NH₃ >25ppm h | Mortality-risk proxy | Reward |
|---|---:|---:|---:|---:|---:|---:|---:|
| Double Q-learning (RL) | 67.7 | 3378 | 2.2 | 14.7 | 0.1 | 0.014 | -430 |
| Fixed schedule | 27.9 | 987 | 17.5 | 76.8 | 0.0 | 0.003 | -2217 |
| Threshold thermostat | 79.0 | 2165 | 8.0 | 10.9 | 0.0 | 0.000 | -428 |
| Oracle lookahead | 88.5 | 1066 | 0.6 | 4.8 | 5.3 | 0.000 | -146 |

### cold
| Controller | Comfort band % | Energy kWh | Heat-stress h | Cold-stress h | NH₃ >25ppm h | Mortality-risk proxy | Reward |
|---|---:|---:|---:|---:|---:|---:|---:|
| Double Q-learning (RL) | 32.2 | 5036 | 4.1 | 53.5 | 30.7 | 0.354 | -915 |
| Fixed schedule | 0.0 | 987 | 0.0 | 168.0 | 0.0 | 0.000 | -9237 |
| Threshold thermostat | 38.8 | 5804 | 0.0 | 54.8 | 2.2 | 0.000 | -924 |
| Oracle lookahead | 53.4 | 5244 | 0.0 | 42.0 | 24.1 | 0.004 | -698 |

### humid_monsoon
| Controller | Comfort band % | Energy kWh | Heat-stress h | Cold-stress h | NH₃ >25ppm h | Mortality-risk proxy | Reward |
|---|---:|---:|---:|---:|---:|---:|---:|
| Double Q-learning (RL) | 88.6 | 2453 | 2.3 | 2.6 | 0.0 | 0.405 | -633 |
| Fixed schedule | 49.9 | 987 | 7.8 | 47.9 | 0.0 | 0.103 | -1490 |
| Threshold thermostat | 84.6 | 1207 | 11.9 | 0.0 | 0.0 | 0.446 | -533 |
| Oracle lookahead | 93.2 | 1309 | 3.9 | 0.0 | 0.5 | 0.251 | -397 |

### severe_heatwave (untrained)
| Controller | Comfort band % | Energy kWh | Heat-stress h | Cold-stress h | NH₃ >25ppm h | Mortality-risk proxy | Reward |
|---|---:|---:|---:|---:|---:|---:|---:|
| Double Q-learning (RL) | 57.2 | 2244 | 25.1 | 9.3 | 0.0 | 0.016 | -827 |
| Fixed schedule | 24.0 | 987 | 102.5 | 6.7 | 0.0 | 0.903 | -4539 |
| Threshold thermostat | 54.8 | 2213 | 36.8 | 14.1 | 0.0 | 0.030 | -1446 |
| Oracle lookahead | 64.9 | 1193 | 12.8 | 8.8 | 0.0 | 0.000 | -390 |

![Temperature trajectories](docs/images/temperature_trajectories.png)

![Learning curve](docs/images/learning_curve.png)

![Per-regime comparison](docs/images/regime_comparison.png)

## Honest interpretation

- **RL crushes the fixed schedule everywhere** (e.g. mild comfort 63.8% vs 7.2%;
  heatwave heat-stress 25.1 h vs 102.5 h), but that baseline never heats and ignores
  every sensor, so this is the easy bar.
- **The thermostat still wins on reward in mild and humid-monsoon weather**
  (−316 vs −517; −533 vs −633) and uses far less energy there. RL roughly **ties**
  the thermostat on reward in warm (−430 vs −428) and cold (−915 vs −924) regimes
  while spending more energy in warm weather — it trades energy for much lower
  heat-stress hours (2.2 h vs 8.0 h warm; 2.3 h vs 11.9 h humid).
- **The untrained severe heatwave is where RL generalises best relative to the
  thermostat:** comfort 57.2% vs 54.8%, heat-stress 25.1 h vs 36.8 h, reward −827 vs
  −1446 at similar energy. The learned policy apparently commits to pads/fans earlier
  than the hand-set thresholds. This is one synthetic regime, not proof of real-world
  robustness.
- **Cold weather is everyone's failure mode:** even the oracle only reaches 53.4%
  comfort, because young birds need ~32 °C while outside air is ~14 °C and heating is
  expensive. RL additionally lets ammonia exceed 25 ppm for 30.7 h in the cold regime
  (it under-ventilates to conserve heat) — a genuine policy flaw the thermostat
  avoids (2.2 h).
- **The oracle beats RL everywhere**, as it should: it reads the true future weather
  inside cloned simulators. The gap (e.g. warm reward −146 vs −430) is an upper-bound
  proxy for what better state representation, function approximation or forecasting
  could recover.
- Only **41.6% of the 1,944 discretised states were visited** during training, so the
  prior initialisation still shapes behaviour in rare states. More training, finer
  bins or tile coding / function approximation are the obvious next steps.

## How to run

```bash
pip install -r requirements.txt
python3 scripts/run_experiment.py --seed 42     # ~3-4 minutes
python3 -m unittest discover -s tests -v        # 54 tests
```

Options: `--train-episodes`, `--eval-seeds`, `--out`, `--figures-dir`. The run writes
`results.json` and regenerates the three figures in `docs/images/` from the actual
run data. Everything is seeded and deterministic for a fixed seed.

## Project structure

```
poultry_rl/          weather, environment, agent, baselines, metrics,
                     pipeline, plotting, cli
scripts/             run_experiment.py entry point
tests/               54 unit tests
docs/images/         figures generated from run data
results.json         measured metrics (seed 42)
```

## Limitations

- Synthetic simulator with hand-chosen parameters; not calibrated against any real
  house, breed, feed programme or climate, and not validated on real farms.
- Single-zone, well-mixed air; no spatial gradients, litter moisture dynamics,
  disease, feed/water intake or growth-performance model.
- Tabular state discretisation causes aliasing (e.g. identical bins for different
  exact temperatures) and leaves most states unvisited.
- Reward weights encode one particular welfare/energy trade-off; a farmer's optimum
  may differ, and the energy term is a proxy, not a price forecast.
- The oracle uses perfect future weather and is not deployable as-is.
- Do not use this to control a real poultry house.

## Licence

MIT — see [LICENSE](LICENSE).
