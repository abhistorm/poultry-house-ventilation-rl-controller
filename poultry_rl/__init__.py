"""Poultry-house ventilation RL controller (synthetic simulation study)."""
from .agent import DoubleQLearningAgent, discretise, state_index
from .baselines import (FixedScheduleController, OracleLookaheadController,
                        RLController, ThresholdThermostatController)
from .environment import ACTIONS, PoultryHouseEnv, target_temp_c
from .pipeline import run_experiment, train_agent

__all__ = ["ACTIONS", "DoubleQLearningAgent", "FixedScheduleController",
           "OracleLookaheadController", "PoultryHouseEnv", "RLController",
           "ThresholdThermostatController", "discretise", "run_experiment",
           "state_index", "target_temp_c", "train_agent"]
__version__ = "1.0.0"
