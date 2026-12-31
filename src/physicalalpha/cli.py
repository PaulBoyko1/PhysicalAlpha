"""Command-line entry point for a reproducible PhysicalAlpha experiment."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from dataclasses import asdict

from physicalalpha.domain import OscillatorParameters, State
from physicalalpha.experiment import run_synthetic_experiment
from physicalalpha.fitting import ParameterGrid


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fit a damped oscillator on a chronological training window."
    )
    parser.add_argument("--duration", type=float, default=8.0)
    parser.add_argument("--step", type=float, default=0.02, help="synthetic truth integration step")
    parser.add_argument(
        "--fit-step", type=float,
        help="independent fitting and holdout integration step (default: --step)",
    )
    parser.add_argument("--noise-std", type=float, default=0.01)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--truth-stiffness", type=float, default=4.0)
    parser.add_argument("--truth-damping", type=float, default=0.3)
    parser.add_argument("--mass", type=float, default=1.0, help="known mass of the oscillator")
    parser.add_argument("--initial-position", type=float, default=1.0)
    parser.add_argument("--initial-velocity", type=float, default=0.0)
    parser.add_argument("--drive-amplitude", type=float, default=0.0)
    parser.add_argument(
        "--drive-frequency", type=float, default=0.0,
        help="known angular frequency of sinusoidal forcing (radians/time unit)",
    )
    parser.add_argument(
        "--stiffness-candidates", type=float, nargs="+", default=(2.5, 3.0, 3.5, 4.0, 4.5, 5.0)
    )
    parser.add_argument(
        "--damping-candidates", type=float, nargs="+", default=(0.0, 0.1, 0.2, 0.3, 0.4, 0.5)
    )
    parser.add_argument("--observation-stride", type=int, default=5)
    parser.add_argument("--train-fraction", type=float, default=0.65)
    parser.add_argument(
        "--include-holdout-series", action="store_true",
        help="include chronological synthetic observation/model/baseline rows in JSON",
    )
    parser.add_argument(
        "--include-fit-grid", action="store_true",
        help="include each distinct grid candidate's training error and status in JSON",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    parser = _parser()
    args = parser.parse_args(argv)
    observation_stride = args.observation_stride
    train_fraction = args.train_fraction

    try:
        initial_state = State(position=args.initial_position, velocity=args.initial_velocity)
        truth = OscillatorParameters(
            mass=args.mass, stiffness=args.truth_stiffness, damping=args.truth_damping,
            drive_amplitude=args.drive_amplitude, drive_frequency=args.drive_frequency,
        )
        grid = ParameterGrid(
            stiffnesses=tuple(args.stiffness_candidates),
            dampings=tuple(args.damping_candidates),
        )
        experiment = run_synthetic_experiment(
            truth=truth,
            initial_state=initial_state,
            duration=args.duration,
            simulation_step=args.step,
            observation_stride=observation_stride,
            noise_std=args.noise_std,
            seed=args.seed,
            grid=grid,
            train_fraction=train_fraction,
            include_holdout_series=args.include_holdout_series,
            include_fit_grid=args.include_fit_grid,
            fit_step=args.fit_step,
        )
    except ValueError as error:
        parser.error(str(error))

    payload: dict[str, object] = {
        "experiment": {
            "kind": "synthetic_damped_oscillator",
            "duration": args.duration,
            "simulation_step": args.step,
            "fit_step": args.step if args.fit_step is None else args.fit_step,
            "observation_stride": observation_stride,
            "observation_includes_endpoint": True,
            "noise_std": args.noise_std,
            "seed": args.seed,
            "train_fraction": train_fraction,
            "mass": truth.mass,
            "drive_amplitude": truth.drive_amplitude,
            "drive_frequency": truth.drive_frequency,
            "initial_position": initial_state.position,
            "initial_velocity": initial_state.velocity,
            "stiffness_candidates": grid.stiffnesses,
            "damping_candidates": grid.dampings,
        },
        "truth": {
            "stiffness": experiment.truth.stiffness,
            "damping": experiment.truth.damping,
        },
        "fit": {
            "stiffness": experiment.fit.parameters.stiffness,
            "damping": experiment.fit.parameters.damping,
            "training_mse": experiment.fit.training_mse,
            "training_rmse": experiment.fit.training_rmse,
            "runner_up_rmse": experiment.fit.runner_up_rmse,
            "candidate_count": experiment.fit.candidate_count,
            "failed_candidate_count": experiment.fit.failed_candidate_count,
            "tied_best_count": experiment.fit.tied_best_count,
            "training_count": experiment.fit.training_count,
        },
        "holdout": {
            "model_rmse": experiment.holdout.model_rmse,
            "persistence_rmse": experiment.holdout.persistence_rmse,
            "model_beats_persistence": experiment.holdout.model_beats_persistence,
            "count": experiment.holdout.count,
        },
        "split": {
            "training_end": experiment.split.training[-1].time,
            "holdout_start": experiment.split.holdout[0].time,
            "holdout_end": experiment.split.holdout[-1].time,
        },
    }
    if args.include_holdout_series:
        payload["holdout_series"] = [asdict(point) for point in experiment.holdout.series]
    if args.include_fit_grid:
        payload["fit_grid"] = [asdict(candidate) for candidate in experiment.fit.candidate_series]
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
