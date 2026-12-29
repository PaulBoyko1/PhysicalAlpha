import json
import subprocess
import sys
from math import sqrt

import pytest

from physicalalpha.domain import Observation, OscillatorParameters, State
from physicalalpha.experiment import evaluate_holdout


def test_holdout_series_is_opt_in_and_uses_the_same_metric_inputs() -> None:
    parameters = OscillatorParameters(1.0, 4.0, 0.3)
    initial = State(1.0, 0.0)
    training = [Observation(0.0, 1.0), Observation(0.1, 0.98)]
    holdout = [Observation(0.2, 0.93), Observation(0.3, 0.84)]
    compact = evaluate_holdout(
        parameters, initial_state=initial, training=training, holdout=holdout, time_step=0.02,
    )
    detailed = evaluate_holdout(
        parameters, initial_state=initial, training=training, holdout=holdout, time_step=0.02,
        include_series=True,
    )
    assert compact.series == ()
    assert detailed.model_rmse == compact.model_rmse
    assert detailed.persistence_rmse == compact.persistence_rmse
    assert [point.time for point in detailed.series] == [0.2, 0.3]
    assert [point.observed_position for point in detailed.series] == [0.93, 0.84]
    assert all(point.persistence_position == 0.98 for point in detailed.series)
    assert detailed.model_rmse == pytest.approx(sqrt(sum(
        (point.observed_position - point.simulated_position)**2 for point in detailed.series
    ) / len(detailed.series)))


def test_cli_series_rows_reproduce_both_report_metrics_and_boundaries() -> None:
    command = [sys.executable, "-m", "physicalalpha", "--duration", "2.03", "--seed", "12"]
    compact = json.loads(subprocess.check_output(command, text=True))
    detailed = json.loads(subprocess.check_output(
        [*command, "--include-holdout-series"], text=True
    ))
    rows = detailed.pop("holdout_series")
    assert detailed == compact
    assert len(rows) == compact["holdout"]["count"]
    times = [row["time"] for row in rows]
    assert times == sorted(set(times))
    assert compact["split"]["training_end"] < times[0] == compact["split"]["holdout_start"]
    assert times[-1] == compact["split"]["holdout_end"] == 2.03
    for value_name, metric_name in (
        ("simulated_position", "model_rmse"), ("persistence_position", "persistence_rmse")
    ):
        recomputed = sqrt(sum(
            (row["observed_position"] - row[value_name])**2 for row in rows
        ) / len(rows))
        assert recomputed == pytest.approx(compact["holdout"][metric_name])
