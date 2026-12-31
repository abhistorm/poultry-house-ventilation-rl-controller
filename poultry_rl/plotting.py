"""Figures generated from actual run data (matplotlib)."""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .weather import TRAIN_REGIMES, UNTRAINED_REGIME

LABELS = {"double_q_learning": "Double Q-learning (RL)",
          "fixed_schedule": "Fixed schedule",
          "threshold_thermostat": "Threshold thermostat",
          "oracle_lookahead": "Oracle lookahead"}
COLORS = {"double_q_learning": "#1b7f4d", "fixed_schedule": "#b03a2e",
          "threshold_thermostat": "#2166ac", "oracle_lookahead": "#7d3c98"}


def plot_trajectories(traces: dict, path: str) -> str:
    fig, ax = plt.subplots(figsize=(10, 4.6))
    rl = traces["double_q_learning"]
    hours = np.arange(len(rl["temp_c"])) * 0.25
    target = np.array(rl["target_c"])
    ax.fill_between(hours, target - 2, target + 2, color="#1b7f4d",
                    alpha=0.15, label="Comfort band (target ±2 °C)")
    ax.plot(hours, rl["outside_temp_c"], color="#999999", lw=1,
            ls="--", label="Outside temperature")
    def smooth(values, window=4):  # 1-hour rolling mean of 15-min steps
        v = np.asarray(values, dtype=float)
        padded = np.pad(v, window // 2, mode="edge")
        return np.convolve(padded, np.ones(window) / window,
                           mode="valid")[:len(v)]
    ax.plot(hours, smooth(traces["threshold_thermostat"]["temp_c"]),
            color=COLORS["threshold_thermostat"], lw=1.4,
            label="Indoor — threshold thermostat (1 h mean)")
    ax.plot(hours, smooth(rl["temp_c"]), color=COLORS["double_q_learning"],
            lw=1.6, label="Indoor — Double Q-learning (1 h mean)")
    ax.set_xlabel("Hours into 7-day episode (warm regime, birds from day 28)")
    ax.set_ylabel("Temperature (°C)")
    ax.set_title("Indoor temperature trajectories — synthetic simulation")
    ax.legend(fontsize=8, ncol=2)
    ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    return path


def plot_learning_curve(history: list[dict], path: str) -> str:
    rewards = np.array([h["train_reward"] for h in history])
    window = 40
    smooth = np.convolve(rewards, np.ones(window) / window, mode="valid")
    fig, ax = plt.subplots(figsize=(9, 4.4))
    ax.plot(rewards, color="#cccccc", lw=0.6, label="Episode reward")
    ax.plot(np.arange(window - 1, len(rewards)), smooth,
            color=COLORS["double_q_learning"], lw=2,
            label=f"{window}-episode moving average")
    ax.set_xlabel("Training episode (regimes round-robin)")
    ax.set_ylabel("Total reward per 7-day episode")
    ax.set_title("Double Q-learning training curve — synthetic simulation")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    return path


def plot_regime_comparison(results: dict, path: str) -> str:
    regimes = list(TRAIN_REGIMES) + [UNTRAINED_REGIME]
    controllers = list(results)
    x = np.arange(len(regimes)); width = 0.2
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    for j, (metric, title, ylabel) in enumerate([
            ("comfort_band_pct", "Time in comfort band", "% of steps"),
            ("energy_kwh", "Energy use per 7 days", "kWh")]):
        ax = axes[j]
        for i, name in enumerate(controllers):
            values = [results[name][r][metric] for r in regimes]
            ax.bar(x + (i - 1.5) * width, values, width,
                   label=LABELS[name], color=COLORS[name])
        ax.set_xticks(x)
        ax.set_xticklabels([r.replace("_", "\n") + ("\n(untrained)"
                            if r == UNTRAINED_REGIME else "") for r in regimes],
                           fontsize=8)
        ax.set_title(title); ax.set_ylabel(ylabel); ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle("Per-regime comparison (held-out seeds) — synthetic simulation")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    return path


def make_all_figures(experiment: dict, out_dir: str) -> list[str]:
    os.makedirs(out_dir, exist_ok=True)
    return [
        plot_trajectories(experiment["_traces"],
                          os.path.join(out_dir, "temperature_trajectories.png")),
        plot_learning_curve(experiment["_history"],
                            os.path.join(out_dir, "learning_curve.png")),
        plot_regime_comparison(
            experiment["results_by_controller_and_regime"],
            os.path.join(out_dir, "regime_comparison.png")),
    ]
