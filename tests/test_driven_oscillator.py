from math import cos, sin

import pytest

from physicalalpha.domain import OscillatorParameters, State
from physicalalpha.simulation import simulate


def test_zero_amplitude_ignores_even_an_unrepresentable_drive_phase() -> None:
    initial = State(1.0, 0.0)
    free = simulate(OscillatorParameters(1.0, 4.0, 0.3), initial, 2.0, 0.1)
    zero_amplitude = simulate(
        OscillatorParameters(1.0, 4.0, 0.3, drive_frequency=1e308),
        initial, 2.0, 0.1,
    )
    assert zero_amplitude == free
    zero_frequency = simulate(
        OscillatorParameters(1.0, 4.0, 0.3, drive_amplitude=1e308),
        initial, 2.0, 0.1,
    )
    assert zero_frequency == free


@pytest.mark.parametrize("frequency", [1.0, 2.0, 3.0])
def test_driven_undamped_spring_matches_closed_form(frequency: float) -> None:
    """Independent zero-state sinusoid response, including resonance."""
    duration = 1.0
    # m=1, k=4, so natural angular frequency is 2 rad/s; A=1.
    if frequency == 2.0:
        expected_position = sin(2 * duration) / 8 - duration * cos(2 * duration) / 4
        expected_velocity = duration * sin(2 * duration) / 2
    else:
        scale = 1 / (4 - frequency**2)
        expected_position = scale * (
            sin(frequency * duration) - frequency / 2 * sin(2 * duration)
        )
        expected_velocity = scale * frequency * (cos(frequency * duration) - cos(2 * duration))
    sample = simulate(
        OscillatorParameters(1.0, 4.0, 0.0, 1.0, frequency),
        State(0.0, 0.0), duration, 0.01,
    )[-1]
    assert sample.position == pytest.approx(expected_position, abs=1e-8)
    assert sample.velocity == pytest.approx(expected_velocity, abs=1e-8)
