import json
import subprocess
import sys

from physicalalpha.domain import OscillatorParameters, State
from physicalalpha.fitting import ParameterGrid, fit_oscillator
from physicalalpha.simulation import observe, simulate


def test_grid_series_reports_distinct_candidates_and_training_only_errors() -> None:
    initial = State(1.0, 0.0)
    observations = observe(simulate(OscillatorParameters(1.0, 4.0, 0.3), initial, 0.4, 0.1))
    grid = ParameterGrid((1e308, 2.0, 2.0, 4.0), (0.3,))
    arguments = dict(initial_state=initial, time_step=0.1, mass=1.0, grid=grid)
    compact = fit_oscillator(observations, **arguments)
    detailed = fit_oscillator(observations, include_candidate_series=True, **arguments)
    assert compact.candidate_series == ()
    assert compact.parameters == detailed.parameters
    assert compact.training_rmse == detailed.training_rmse
    rows = detailed.candidate_series
    assert len(rows) == detailed.candidate_count == 3
    assert [row.stiffness for row in rows] == [1e308, 2.0, 4.0]
    assert rows[0].training_rmse is None
    assert rows[0].status == "nonfinite_trajectory"
    assert rows[1].training_rmse == detailed.runner_up_rmse
    assert rows[2].training_rmse == detailed.training_rmse == 0.0
    assert all(row.status == "ok" for row in rows[1:])


def test_cli_fit_grid_reproduces_reported_fit_and_failure_counts() -> None:
    command = [
        sys.executable, "-m", "physicalalpha", "--duration", "2", "--noise-std", "0",
        "--stiffness-candidates", "1e308", "2", "4", "--damping-candidates", ".3",
    ]
    compact = json.loads(subprocess.check_output(command, text=True))
    detailed = json.loads(subprocess.check_output(
        [*command, "--include-fit-grid"], text=True
    ))
    rows = detailed.pop("fit_grid")
    assert detailed == compact
    fit = compact["fit"]
    assert len(rows) == fit["candidate_count"]
    assert sum(row["training_rmse"] is None for row in rows) == fit["failed_candidate_count"]
    successful = [row for row in rows if row["status"] == "ok"]
    successful.sort(key=lambda row: row["training_rmse"])
    assert successful[0]["training_rmse"] == fit["training_rmse"]
    assert successful[1]["training_rmse"] == fit["runner_up_rmse"]
    assert successful[0]["stiffness"] == fit["stiffness"]
    assert all(set(row) == {"stiffness", "damping", "training_rmse", "status"} for row in rows)
