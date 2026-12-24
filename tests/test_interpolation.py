from math import isclose

import pytest

from physicalalpha.domain import Sample
from physicalalpha.simulation import interpolate_position


def test_interpolation_preserves_exact_sample_position() -> None:
    trajectory = (Sample(0.0, 1e20, 0.0), Sample(1.0, 1.0, 0.0), Sample(2.0, 2.0, 0.0))
    assert interpolate_position(trajectory, 0.0) == 1e20
    assert interpolate_position(trajectory, 1.0) == 1.0
    assert interpolate_position(trajectory, 2.0) == 2.0


def test_interpolation_handles_opposite_extreme_positions() -> None:
    trajectory = (Sample(0.0, -1e308, 0.0), Sample(1.0, 1e308, 0.0))
    assert interpolate_position(trajectory, 0.5) == 0.0


def test_interpolation_uses_nonuniform_sample_times() -> None:
    trajectory = (Sample(0.0, 0.0, 0.0), Sample(0.2, 1.0, 0.0), Sample(0.9, 3.0, 0.0))
    assert isclose(interpolate_position(trajectory, 0.55), 2.0)
    with pytest.raises(ValueError, match="outside"):
        interpolate_position(trajectory, 1.0)
