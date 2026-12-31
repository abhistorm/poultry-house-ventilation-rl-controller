"""Train Double Q-learning across weather regimes; evaluate honestly."""
from __future__ import annotations

import numpy as np

from .agent import DoubleQLearningAgent
from .baselines import (FixedScheduleController, OracleLookaheadController,
                        RLController, ThresholdThermostatController)
from .environment import PoultryHouseEnv
from .metrics import evaluate_controller, run_episode
from .weather import TRAIN_REGIMES, UNTRAINED_REGIME


def train_agent(episodes: int = 1600, seed: int = 42,
                regimes=TRAIN_REGIMES) -> tuple[DoubleQLearningAgent, list[dict]]:
    rng = np.random.default_rng(seed)
    agent = DoubleQLearningAgent(seed=seed)
    history = []
    for ep in range(episodes):
        regime = regimes[ep % len(regimes)]  # round-robin: balanced regimes
        ep_seed = int(rng.integers(0, 100_000))
        start_age = float(rng.uniform(2, 34))
        env = PoultryHouseEnv(regime=regime, seed=ep_seed,
                              start_age_days=start_age)
        obs = env.reset(ep_seed, start_age_days=start_age)
        total, done = 0.0, False
        while not done:
            action = agent.act(obs, explore=True)
            next_obs, reward, done, _ = env.step(action)
            agent.update(obs, action, reward, next_obs, done)
            obs, total = next_obs, total + reward
        agent.decay_epsilon()
        history.append({"episode": ep, "regime": regime,
                        "train_reward": float(total),
                        "epsilon": float(agent.epsilon)})
    return agent, history


def run_experiment(seed: int = 42, train_episodes: int = 1600,
                   eval_seeds: int = 12) -> dict:
    agent, history = train_agent(episodes=train_episodes, seed=seed)
    controllers = {
        "double_q_learning": RLController(agent),
        "fixed_schedule": FixedScheduleController(),
        "threshold_thermostat": ThresholdThermostatController(),
        "oracle_lookahead": OracleLookaheadController(),
    }
    held_out = list(range(10_000, 10_000 + eval_seeds))  # never trained on
    all_regimes = list(TRAIN_REGIMES) + [UNTRAINED_REGIME]
    results = {name: evaluate_controller(ctrl, all_regimes, held_out)
               for name, ctrl in controllers.items()}
    # One traced warm-regime episode for the trajectory figure.
    traces = {name: run_episode(controllers[name], "warm", held_out[0],
                                 start_age_days=28.0, record_trace=True)["trace"]
              for name in ("double_q_learning", "threshold_thermostat")}
    # Learning-curve summary in 50-episode blocks.
    rewards = np.array([h["train_reward"] for h in history])
    blocks = [float(rewards[i:i + 50].mean())
              for i in range(0, len(rewards) - 49, 50)]
    return {
        "seed": seed,
        "synthetic_simulation": True,
        "validated_on_real_farms": False,
        "train_episodes": train_episodes,
        "train_regimes": list(TRAIN_REGIMES),
        "untrained_regime": UNTRAINED_REGIME,
        "eval_seeds_per_regime": eval_seeds,
        "episode_days": 7,
        "agent": {"visited_state_fraction": agent.visited_fraction(),
                  "updates": agent.updates, "final_epsilon": agent.epsilon},
        "learning_curve_50ep_block_means": blocks,
        "results_by_controller_and_regime": results,
        "_traces": traces,
        "_history": history,
    }
