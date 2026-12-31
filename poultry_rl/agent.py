"""Tabular Double Q-learning from scratch (no gym / sklearn / PyTorch)."""
from __future__ import annotations

import numpy as np

from .environment import ACTIONS

DEV_EDGES = (-5.0, -3.0, -1.5, -0.5, 0.5, 1.5, 3.0, 5.0)   # 9 bins
RH_EDGES = (60.0, 80.0)                                    # 3 bins
NH3_EDGES = (10.0, 25.0, 40.0)                              # 4 bins
AGE_EDGES = (14.0, 28.0)                                    # 3 bins
OUT_EDGES = (20.0, 29.0)                                   # 3 bins
STATE_DIMS = (9, 3, 4, 3, 3, 2)  # dev, rh, nh3, age, outside, day/night


def discretise(obs: dict) -> tuple[int, ...]:
    return (
        int(np.digitize(obs["temp_deviation"], DEV_EDGES)),
        int(np.digitize(obs["rh_pct"], RH_EDGES)),
        int(np.digitize(obs["nh3_ppm"], NH3_EDGES)),
        int(np.digitize(obs["age_days"], AGE_EDGES)),
        int(np.digitize(obs["outside_temp_c"], OUT_EDGES)),
        1 if 6.0 <= obs["hour_of_day"] < 18.0 else 0,
    )


def state_index(state: tuple[int, ...]) -> int:
    idx = 0
    for value, dim in zip(state, STATE_DIMS):
        if not 0 <= value < dim:
            raise ValueError(f"state component {value} outside dim {dim}")
        idx = idx * dim + value
    return idx


N_STATES = int(np.prod(STATE_DIMS))


class DoubleQLearningAgent:
    """Double Q-learning: two tables, each updated with the other's values,
    which reduces the maximisation bias of plain Q-learning."""

    def __init__(self, alpha: float = 0.10, gamma: float = 0.95,
                 epsilon: float = 1.0, epsilon_min: float = 0.03,
                 epsilon_decay: float = 0.997, seed: int = 42):
        self.alpha, self.gamma = alpha, gamma
        self.epsilon, self.epsilon_min = epsilon, epsilon_min
        self.epsilon_decay = epsilon_decay
        self.rng = np.random.default_rng(seed)
        self.q_a = self._prior_q()
        self.q_b = self._prior_q()
        self.visits = np.zeros(N_STATES, dtype=int)
        self.updates = 0

    @staticmethod
    def _prior_q() -> np.ndarray:
        """Pessimistic Q initialisation with a disclosed heuristic prior.

        Rewards are always negative, so zero-initialised tables make
        never-tried actions look best in novel states (the greedy policy
        then seals the house). Starting every action at -40 with a small
        prior bonus for physically sensible actions (fans/pads when hot,
        heater when cold, ventilation when ammonia is high) removes that
        pathology; training updates overwrite the prior where data exists.
        """
        q = np.full((N_STATES, len(ACTIONS)), -40.0)
        dev_centres = (-6.0, -4.0, -2.25, -1.0, 0.0, 1.0, 2.25, 4.0, 6.0)
        for s in range(N_STATES):
            dims = STATE_DIMS
            idx, decoded = s, [0] * len(dims)
            for i in range(len(dims) - 1, -1, -1):
                decoded[i] = idx % dims[i]
                idx //= dims[i]
            dev = dev_centres[decoded[0]]
            nh3_bin = decoded[2]
            for a, (fan, pad, heater) in enumerate(ACTIONS):
                bonus = 0.0
                if dev > 1.5:
                    bonus += {0: -4, 1: 0, 2: 2, 3: 4}[fan] + (3 if pad else 0)
                    bonus -= 6 if heater else 0
                elif dev > 0.5:
                    bonus += {0: -2, 1: 1, 2: 3, 3: 2}[fan] + (1 if pad else 0)
                elif dev < -1.5:
                    bonus += (6 if heater else -4) + {0: 2, 1: 0, 2: -2, 3: -4}[fan]
                else:
                    bonus += {0: 1, 1: 2, 2: 0, 3: -2}[fan]
                    bonus -= 4 if heater else 0
                if nh3_bin >= 2:
                    bonus += {0: -3, 1: 1, 2: 2, 3: 2}[fan]
                q[s, a] += bonus
        return q

    @property
    def q_mean(self) -> np.ndarray:
        return 0.5 * (self.q_a + self.q_b)

    def act(self, obs: dict, explore: bool = True) -> int:
        if explore and self.rng.random() < self.epsilon:
            return int(self.rng.integers(len(ACTIONS)))
        s = state_index(discretise(obs))
        return int(np.argmax(self.q_mean[s]))

    def greedy_action(self, obs: dict) -> int:
        return self.act(obs, explore=False)

    def update(self, obs: dict, action: int, reward: float,
               next_obs: dict, done: bool) -> float:
        s = state_index(discretise(obs))
        s_next = state_index(discretise(next_obs))
        self.visits[s] += 1
        # Alternate which table learns; evaluate with the other table.
        if self.rng.random() < 0.5:
            learner, evaluator = self.q_a, self.q_b
        else:
            learner, evaluator = self.q_b, self.q_a
        if done:
            target = reward
        else:
            best_next = int(np.argmax(learner[s_next]))
            target = reward + self.gamma * evaluator[s_next, best_next]
        td_error = target - learner[s, action]
        learner[s, action] += self.alpha * td_error
        self.updates += 1
        return float(td_error)

    def decay_epsilon(self) -> float:
        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        return self.epsilon

    def visited_fraction(self) -> float:
        return float(np.mean(self.visits > 0))
