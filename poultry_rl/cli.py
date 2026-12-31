"""Command-line entry point: python -m poultry_rl.cli --seed 42"""
from __future__ import annotations

import argparse
import json
import os

from .pipeline import run_experiment
from .plotting import make_all_figures


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-episodes", type=int, default=1600)
    parser.add_argument("--eval-seeds", type=int, default=12)
    parser.add_argument("--out", default="results.json")
    parser.add_argument("--figures-dir", default="docs/images")
    args = parser.parse_args(argv)

    experiment = run_experiment(seed=args.seed,
                                train_episodes=args.train_episodes,
                                eval_seeds=args.eval_seeds)
    figures = make_all_figures(experiment, args.figures_dir)
    public = {k: v for k, v in experiment.items() if not k.startswith("_")}
    with open(args.out, "w") as fh:
        json.dump(public, fh, indent=2)
    print(f"wrote {args.out} and figures: {', '.join(figures)}")
    for regime, metrics in \
            public["results_by_controller_and_regime"]["double_q_learning"].items():
        print(f"RL {regime:18s} comfort={metrics['comfort_band_pct']:.1f}% "
              f"energy={metrics['energy_kwh']:.0f} kWh "
              f"heat-stress={metrics['heat_stress_hours']:.1f} h "
              f"reward={metrics['total_reward']:.1f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
