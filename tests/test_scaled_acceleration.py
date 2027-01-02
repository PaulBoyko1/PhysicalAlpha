import pytest

from physicalalpha.domain import OscillatorParameters, State
from physicalalpha.simulation import acceleration, simulate


def test_large_common_force_scaling_preserves_acceleration_and_trajectory() -> None:
    initial = State(2.0, -0.5)
    ordinary = OscillatorParameters(1.0, 1.0, 0.5)
    scaled = OscillatorParameters(1e308, 1e308, 5e307)
    assert acceleration(0.0, initial, scaled) == pytest.approx(-1.75)
    reference = simulate(ordinary, initial, 0.5, 0.05)
    actual = simulate(scaled, initial, 0.5, 0.05)
    for expected, sample in zip(reference, actual, strict=True):
        assert sample.position == pytest.approx(expected.position, rel=1e-14)
        assert sample.velocity == pytest.approx(expected.velocity, rel=1e-14)


def test_opposing_overflowing_forces_can_cancel() -> None:
    assert acceleration(
        0.0, State(2.0, -2.0), OscillatorParameters(1.0, 1e308, 1e308)
    ) == 0.0
