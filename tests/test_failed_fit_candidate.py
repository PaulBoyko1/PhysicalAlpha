import json
import subprocess
import sys

import pytest

from physicalalpha.domain import Observation, OscillatorParameters, State
from physicalalpha.fitting import ParameterGrid, fit_oscillator
from physicalalpha.simulation import NumericalSimulationError, observe, simulate


def test_failed_numerical_grid_candidate_does_not_hide_valid_fit() -> None:
    initial = State(1.0, 0.0)
    observations = observe(simulate(OscillatorParameters(1.0, 4.0, 0.3), initial, 0.4, 0.1))
    result = fit_oscillator(
        observations, initial_state=initial, time_step=0.1, mass=1.0,
        grid=ParameterGrid((1e308, 4.0), (0.3,)),
    )
    assert result.parameters.stiffness == 4.0
    assert result.training_rmse == 0.0
    assert result.candidate_count == 2
    assert result.failed_candidate_count == 1
    assert result.runner_up_rmse is None
    assert result.tied_best_count == 1


def test_all_numerically_failed_candidates_raise_explicit_error() -> None:
    initial = State(1.0, 0.0)
    observations = observe(simulate(OscillatorParameters(1.0, 4.0, 0.3), initial, 0.4, 0.1))
    with pytest.raises(ValueError, match="no grid candidate"):
        fit_oscillator(
            observations, initial_state=initial, time_step=0.1, mass=1.0,
            grid=ParameterGrid((1e308,), (0.3,)),
        )
    with pytest.raises(NumericalSimulationError, match="nonfinite"):
        simulate(OscillatorParameters(1.0, 1e308, 0.3), initial, 0.4, 0.1)


def test_cli_reports_failed_candidate_and_keeps_successful_fit() -> None:
    report = json.loads(subprocess.check_output(
        [sys.executable, "-m", "physicalalpha", "--duration", "2", "--noise-std", "0",
         "--stiffness-candidates", "1e308", "4", "--damping-candidates", ".3"],
        text=True,
    ))
    assert report["fit"]["failed_candidate_count"] == 1
    assert report["fit"]["candidate_count"] == 2
    assert report["fit"]["stiffness"] == 4.0


def test_invalid_step_budget_is_not_misclassified_as_failed_candidate() -> None:
    initial = State(1.0, 0.0)
    observations = observe(simulate(OscillatorParameters(1.0, 4.0, 0.3), initial, 0.4, 0.1))
    with pytest.raises(ValueError, match="exceeds max_steps"):
        fit_oscillator(
            observations, initial_state=initial, time_step=1e-300, mass=1.0,
            grid=ParameterGrid((4.0,), (0.3,)),
        )

def test_unrepresentable_candidate_rmse_does_not_hide_exact_fit() -> None:
    initial = State(1e308, 0.0)
    trajectory = simulate(OscillatorParameters(1.0, 0.01, 0.0), initial, 3.2, 0.1)
    observations = [Observation(sample.time, sample.position) for sample in trajectory[-3:]]
    result = fit_oscillator(
        observations, initial_state=initial, time_step=0.1, mass=1.0,
        grid=ParameterGrid((1.0, 0.01), (0.0,)), include_candidate_series=True,
    )
    assert result.parameters.stiffness == 0.01
    assert result.training_rmse == 0.0
    assert result.failed_candidate_count == 1
    assert result.runner_up_rmse is None
    assert result.candidate_series[0].status == "unrepresentable_rmse"
    assert result.candidate_series[0].training_rmse is None
    assert result.candidate_series[1].status == "ok"
