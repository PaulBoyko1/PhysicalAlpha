import json
import subprocess
import sys

from physicalalpha.domain import OscillatorParameters, State
from physicalalpha.simulation import observe, simulate


def test_endpoint_sampling_keeps_existing_seeded_values_and_appends_final_observation() -> None:
    trajectory = simulate(OscillatorParameters(1.0, 4.0, 0.3), State(1.0, 0.0), 2.03, 0.02)
    regular = observe(trajectory, stride=5, noise_std=0.01, seed=123)
    extended = observe(trajectory, stride=5, noise_std=0.01, seed=123, include_endpoint=True)
    assert regular[-1].time == 2.0
    assert extended[:-1] == regular
    assert extended[-1].time == 2.03
    assert extended == observe(
        trajectory, stride=5, noise_std=0.01, seed=123, include_endpoint=True
    )


def test_endpoint_sampling_does_not_duplicate_aligned_final_sample() -> None:
    trajectory = simulate(OscillatorParameters(1.0, 4.0, 0.3), State(1.0, 0.0), 2.0, 0.02)
    regular = observe(trajectory, stride=5, seed=123)
    assert observe(trajectory, stride=5, seed=123, include_endpoint=True) == regular


def test_synthetic_cli_reports_the_actual_requested_holdout_horizon() -> None:
    result = json.loads(subprocess.check_output(
        [sys.executable, "-m", "physicalalpha", "--duration", "2.03", "--noise-std", "0"],
        text=True,
    ))
    assert result["experiment"]["observation_includes_endpoint"] is True
    assert result["split"]["holdout_end"] == result["experiment"]["duration"] == 2.03
