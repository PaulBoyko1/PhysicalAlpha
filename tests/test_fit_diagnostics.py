import json
import subprocess
import sys

import pytest

from physicalalpha.domain import OscillatorParameters, State
from physicalalpha.fitting import ParameterGrid, fit_oscillator
from physicalalpha.simulation import observe, simulate


def test_grid_diagnostics_distinguish_exact_ties_from_repeated_candidates() -> None:
    initial = State(0.0, 0.0)
    observations = observe(simulate(OscillatorParameters(1.0, 4.0, 0.3), initial, 0.5, 0.1))
    result = fit_oscillator(
        observations, initial_state=initial, time_step=0.1, mass=1.0,
        grid=ParameterGrid((2.0, 2.0, 4.0), (0.3, 0.3, 0.1)),
    )
    assert result.parameters.stiffness == 2.0  # Stable first-candidate tie breaking.
    assert result.candidate_count == result.tied_best_count == 4
    assert result.training_rmse == result.runner_up_rmse == 0.0


def test_grid_diagnostics_match_independently_fitted_candidate_errors() -> None:
    initial = State(1.0, 0.0)
    observations = observe(simulate(OscillatorParameters(1.0, 4.0, 0.3), initial, 0.5, 0.1))
    candidates = (2.0, 4.0, 5.0)
    individual = [
        fit_oscillator(
            observations, initial_state=initial, time_step=0.1, mass=1.0,
            grid=ParameterGrid((stiffness,), (0.3,)),
        )
        for stiffness in candidates
    ]
    assert all(result.runner_up_rmse is None for result in individual)
    multi = fit_oscillator(
        observations, initial_state=initial, time_step=0.1, mass=1.0,
        grid=ParameterGrid(candidates, (0.3,)),
    )
    errors = sorted(result.training_mse**0.5 for result in individual)
    assert multi.candidate_count == 3
    assert multi.tied_best_count == 1
    assert multi.training_rmse == pytest.approx(errors[0])
    assert multi.runner_up_rmse == pytest.approx(errors[1])


def test_cli_includes_grid_diagnostics() -> None:
    report = json.loads(subprocess.check_output(
        [sys.executable, "-m", "physicalalpha", "--duration", "2", "--noise-std", "0"],
        text=True,
    ))
    assert report["fit"]["candidate_count"] == 36
    assert report["fit"]["tied_best_count"] == 1
    assert report["fit"]["training_rmse"] == 0.0
    assert report["fit"]["runner_up_rmse"] > 0.0
