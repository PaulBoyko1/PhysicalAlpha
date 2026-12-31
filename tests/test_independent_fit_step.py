import json
import subprocess
import sys

import pytest

from physicalalpha.domain import OscillatorParameters, State
from physicalalpha.experiment import run_synthetic_experiment
from physicalalpha.fitting import ParameterGrid


def test_model_step_does_not_change_synthetic_observations_or_persistence() -> None:
    arguments = dict(
        truth=OscillatorParameters(1.0, 4.0, 0.3),
        initial_state=State(1.0, 0.0),
        duration=2.0,
        simulation_step=0.02,
        observation_stride=5,
        noise_std=0.0,
        seed=7,
        grid=ParameterGrid((4.0,), (0.3,)),
        include_holdout_series=True,
    )
    same = run_synthetic_experiment(**arguments)
    explicit_same = run_synthetic_experiment(fit_step=0.02, **arguments)
    coarse = run_synthetic_experiment(fit_step=0.2, **arguments)
    assert same == explicit_same
    assert same.split == coarse.split
    assert same.holdout.persistence_rmse == coarse.holdout.persistence_rmse
    assert same.fit.training_rmse == same.holdout.model_rmse == 0.0
    assert coarse.fit.training_rmse is not None
    assert coarse.fit.training_rmse > 0.0
    assert coarse.holdout.model_rmse > 0.0
    assert coarse.holdout.series[-1].time == 2.0


def test_cli_reports_independent_integration_steps() -> None:
    command = [sys.executable, "-m", "physicalalpha", "--duration", "2", "--noise-std", "0",
               "--step", ".02", "--fit-step", ".2", "--stiffness-candidates", "4",
               "--damping-candidates", ".3", "--include-holdout-series"]
    report = json.loads(subprocess.check_output(command, text=True))
    assert report["experiment"]["simulation_step"] == 0.02
    assert report["experiment"]["fit_step"] == 0.2
    assert report["holdout"]["model_rmse"] > 0
    assert report["fit"]["training_rmse"] > 0
    assert json.loads(subprocess.check_output(command, text=True)) == report


@pytest.mark.parametrize("step", ["0", "-1", "nan", "inf"])
def test_cli_rejects_invalid_independent_model_step(step: str) -> None:
    result = subprocess.run(
        [sys.executable, "-m", "physicalalpha", "--fit-step", step],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 2
    assert "fit_step must be finite and positive" in result.stderr
    assert not result.stdout
