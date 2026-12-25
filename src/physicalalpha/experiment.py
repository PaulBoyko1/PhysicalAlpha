"""Chronological evaluation for a reproducible physics-informed experiment."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import fsum, isfinite, sqrt

from physicalalpha.domain import Observation, OscillatorParameters, State
from physicalalpha.fitting import FitResult, ParameterGrid, fit_oscillator
from physicalalpha.simulation import interpolate_position, observe, simulate


@dataclass(frozen=True)
class ChronologicalSplit:
    training: tuple[Observation, ...]
    holdout: tuple[Observation, ...]


@dataclass(frozen=True)
class HoldoutMetrics:
    model_rmse: float
    persistence_rmse: float
    count: int

    @property
    def model_beats_persistence(self) -> bool:
        return self.model_rmse < self.persistence_rmse


@dataclass(frozen=True)
class SyntheticExperiment:
    truth: OscillatorParameters
    split: ChronologicalSplit
    fit: FitResult
    holdout: HoldoutMetrics


def _validate_chronological(observations: Sequence[Observation], name: str) -> None:
    previous_time = -1.0
    for observation in observations:
        if observation.time <= previous_time:
            raise ValueError(f"{name} must be strictly chronological")
        previous_time = observation.time


def chronological_split(
    observations: Sequence[Observation],
    *,
    train_fraction: float = 0.65,
) -> ChronologicalSplit:
    """Split an ordered series without allowing future observations into training."""

    if not 0 < train_fraction < 1:
        raise ValueError("train_fraction must be between zero and one")
    if len(observations) < 6:
        raise ValueError("at least six observations are required for a chronological split")

    _validate_chronological(observations, "observations")

    split_index = int(len(observations) * train_fraction)
    if split_index < 3 or len(observations) - split_index < 2:
        raise ValueError("split does not leave enough observations on both sides")

    training = tuple(observations[:split_index])
    holdout = tuple(observations[split_index:])
    if training[-1].time >= holdout[0].time:
        raise ValueError("observations must be strictly chronological")
    return ChronologicalSplit(training=training, holdout=holdout)


def _root_mean_squared_error(actual: Sequence[float], predicted: Sequence[float]) -> float:
    if not actual or len(actual) != len(predicted):
        raise ValueError("actual and predicted series must have the same non-zero length")
    if not all(isfinite(value) for series in (actual, predicted) for value in series):
        raise ValueError("actual and predicted series must be finite")
    residuals = [left - right for left, right in zip(actual, predicted, strict=True)]
    factor = 1.0
    if not all(isfinite(residual) for residual in residuals):
        # Opposite, near-limit values may overflow on subtraction even when
        # the resulting RMSE is representable. Halve before subtracting.
        residuals = [left / 2 - right / 2 for left, right in zip(actual, predicted, strict=True)]
        factor = 2.0
    scale = max(abs(residual) for residual in residuals)
    if scale == 0:
        return 0.0
    relative_mse = fsum((residual / scale) ** 2 for residual in residuals) / len(residuals)
    result = scale * sqrt(relative_mse) * factor
    if not isfinite(result):
        raise ValueError("RMSE is outside the representable floating-point range")
    return result


def evaluate_holdout(
    parameters: OscillatorParameters,
    *,
    initial_state: State,
    training: Sequence[Observation],
    holdout: Sequence[Observation],
    time_step: float,
) -> HoldoutMetrics:
    """Evaluate a fitted model only against post-training observations."""

    if not training or not holdout:
        raise ValueError("training and holdout observations are required")
    _validate_chronological(training, "training observations")
    _validate_chronological(holdout, "holdout observations")
    if training[-1].time >= holdout[0].time:
        raise ValueError("holdout observations must occur after training")

    trajectory = simulate(parameters, initial_state, holdout[-1].time, time_step)
    actual = tuple(observation.position for observation in holdout)
    model_prediction = tuple(
        interpolate_position(trajectory, observation.time) for observation in holdout
    )
    persistence_prediction = tuple(training[-1].position for _ in holdout)

    return HoldoutMetrics(
        model_rmse=_root_mean_squared_error(actual, model_prediction),
        persistence_rmse=_root_mean_squared_error(actual, persistence_prediction),
        count=len(holdout),
    )


def run_synthetic_experiment(
    *,
    truth: OscillatorParameters,
    initial_state: State,
    duration: float,
    simulation_step: float,
    observation_stride: int,
    noise_std: float,
    seed: int,
    grid: ParameterGrid,
    train_fraction: float = 0.65,
) -> SyntheticExperiment:
    """Generate, fit, and evaluate a seeded experiment without hidden data access."""

    trajectory = simulate(truth, initial_state, duration, simulation_step)
    observations = observe(
        trajectory,
        stride=observation_stride,
        noise_std=noise_std,
        seed=seed,
    )
    split = chronological_split(observations, train_fraction=train_fraction)
    fit = fit_oscillator(
        split.training,
        initial_state=initial_state,
        time_step=simulation_step,
        mass=truth.mass,
        grid=grid,
        drive_amplitude=truth.drive_amplitude,
        drive_frequency=truth.drive_frequency,
    )
    holdout = evaluate_holdout(
        fit.parameters,
        initial_state=initial_state,
        training=split.training,
        holdout=split.holdout,
        time_step=simulation_step,
    )
    return SyntheticExperiment(truth=truth, split=split, fit=fit, holdout=holdout)
