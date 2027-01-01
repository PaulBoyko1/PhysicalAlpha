import json
import subprocess
import sys

import pytest

from physicalalpha.domain import OscillatorParameters, Sample, State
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


@pytest.mark.parametrize("stride", [0, -1, True, 1.5])
def test_observe_requires_positive_integer_stride(stride: int) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        observe((Sample(0.0, 0.0, 0.0),), stride=stride)


@pytest.mark.parametrize("middle_time", [0.0, 3.0])
def test_observe_rejects_invalid_timestamps_even_when_striding_skips_them(
    middle_time: float,
) -> None:
    samples = (Sample(0.0, 1.0, 0.0), Sample(middle_time, 2.0, 0.0), Sample(2.0, 3.0, 0.0))
    with pytest.raises(ValueError, match="strictly chronological"):
        observe(samples, stride=2)
