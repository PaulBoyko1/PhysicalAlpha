"""Grid fitting against a strictly chronological training window."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite

from physicalalpha.domain import Observation, OscillatorParameters, State
from physicalalpha.simulation import interpolate_position, simulate


@dataclass(frozen=True)
class ParameterGrid:
    """Candidate stiffness and damping values for an interpretable grid search."""

    stiffnesses: tuple[float, ...]
    dampings: tuple[float, ...]

    def __post_init__(self) -> None:
        if not self.stiffnesses or not self.dampings:
            raise ValueError("parameter grid cannot be empty")
        for stiffness in self.stiffnesses:
            if not isfinite(stiffness) or stiffness <= 0:
                raise ValueError("all stiffness candidates must be finite and positive")
        for damping in self.dampings:
            if not isfinite(damping) or damping < 0:
                raise ValueError("all damping candidates must be finite and non-negative")


@dataclass(frozen=True)
class FitResult:
    parameters: OscillatorParameters
    training_mse: float
    training_count: int


def _validate_training_observations(observations: Sequence[Observation]) -> None:
    if len(observations) < 3:
        raise ValueError("at least three training observations are required")
    previous_time = -1.0
    for observation in observations:
        if observation.time <= previous_time:
            raise ValueError("training observations must be strictly chronological")
        previous_time = observation.time
    if observations[-1].time <= 0:
        raise ValueError("training observations must span positive time")


def fit_oscillator(
    observations: Sequence[Observation],
    *,
    initial_state: State,
    time_step: float,
    mass: float,
    grid: ParameterGrid,
    drive_amplitude: float = 0.0,
    drive_frequency: float = 0.0,
) -> FitResult:
    """Fit only against observations provided by the caller."""

    _validate_training_observations(observations)
    best_result: FitResult | None = None
    duration = observations[-1].time

    for stiffness in grid.stiffnesses:
        for damping in grid.dampings:
            parameters = OscillatorParameters(
                mass=mass,
                stiffness=stiffness,
                damping=damping,
                drive_amplitude=drive_amplitude,
                drive_frequency=drive_frequency,
            )
            trajectory = simulate(parameters, initial_state, duration, time_step)
            squared_error = sum(
                (interpolate_position(trajectory, observation.time) - observation.position) ** 2
                for observation in observations
            )
            mse = squared_error / len(observations)
            candidate = FitResult(
                parameters=parameters,
                training_mse=mse,
                training_count=len(observations),
            )
            if best_result is None or candidate.training_mse < best_result.training_mse:
                best_result = candidate

    if best_result is None:
        raise RuntimeError("parameter grid did not produce a fit")
    return best_result
