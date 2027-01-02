"""Grid fitting against a strictly chronological training window."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite

from physicalalpha.domain import Observation, OscillatorParameters, State
from physicalalpha.metrics import UnrepresentableRMSE, root_mean_squared_error
from physicalalpha.simulation import NumericalSimulationError, interpolate_position, simulate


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
class GridCandidateResult:
    stiffness: float
    damping: float
    training_rmse: float | None
    status: str


@dataclass(frozen=True)
class FitResult:
    parameters: OscillatorParameters
    training_mse: float
    training_count: int
    training_rmse: float | None = None
    runner_up_rmse: float | None = None
    candidate_count: int = 0
    tied_best_count: int = 0
    failed_candidate_count: int = 0
    candidate_series: tuple[GridCandidateResult, ...] = ()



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
    include_candidate_series: bool = False,
) -> FitResult:
    """Fit only against observations provided by the caller."""

    _validate_training_observations(observations)
    best_parameters: OscillatorParameters | None = None
    best_rmse = float("inf")
    runner_up_rmse = float("inf")
    candidate_count = 0
    tied_best_count = 0
    failed_candidate_count = 0
    candidate_series: list[GridCandidateResult] = []
    actual = tuple(observation.position for observation in observations)
    duration = observations[-1].time

    # Repeated values describe the same candidate, not additional evidence.
    for stiffness in dict.fromkeys(grid.stiffnesses):
        for damping in dict.fromkeys(grid.dampings):
            candidate_count += 1
            parameters = OscillatorParameters(
                mass=mass,
                stiffness=stiffness,
                damping=damping,
                drive_amplitude=drive_amplitude,
                drive_frequency=drive_frequency,
            )
            try:
                trajectory = simulate(parameters, initial_state, duration, time_step)
            except NumericalSimulationError:
                failed_candidate_count += 1
                if include_candidate_series:
                    candidate_series.append(
                        GridCandidateResult(stiffness, damping, None, "nonfinite_trajectory")
                    )
                continue
            predicted = tuple(
                interpolate_position(trajectory, observation.time)
                for observation in observations
            )
            try:
                rmse = root_mean_squared_error(actual, predicted)
            except UnrepresentableRMSE:
                failed_candidate_count += 1
                if include_candidate_series:
                    candidate_series.append(
                        GridCandidateResult(stiffness, damping, None, "unrepresentable_rmse")
                    )
                continue
            if include_candidate_series:
                candidate_series.append(GridCandidateResult(stiffness, damping, rmse, "ok"))
            # RMSE and MSE have the same ordering, but squaring too early can
            # underflow to zero or overflow for otherwise distinguishable fits.
            if rmse < best_rmse:
                runner_up_rmse = best_rmse
                best_parameters = parameters
                best_rmse = rmse
                tied_best_count = 1
            elif rmse == best_rmse:
                tied_best_count += 1
                runner_up_rmse = best_rmse
            elif rmse < runner_up_rmse:
                runner_up_rmse = rmse

    if best_parameters is None:
        raise ValueError("no grid candidate produced finite trajectory and representable RMSE")
    mse = best_rmse * best_rmse
    if not isfinite(mse):
        raise ValueError("training MSE is outside the representable floating-point range")
    return FitResult(
        parameters=best_parameters,
        training_mse=mse,
        training_count=len(observations),
        training_rmse=best_rmse,
        runner_up_rmse=runner_up_rmse if candidate_count - failed_candidate_count > 1 else None,
        candidate_count=candidate_count,
        tied_best_count=tied_best_count,
        failed_candidate_count=failed_candidate_count,
        candidate_series=tuple(candidate_series),
    )
