import pytest

from physicalalpha.domain import OscillatorParameters, State
from physicalalpha.simulation import rk4_step, simulate


@pytest.mark.parametrize(("velocity", "step"), [(1e308, 0.1), (2e307, 2.0)])
def test_rk4_avoids_premature_overflow_in_weighted_sum(velocity: float, step: float) -> None:
    # A very weak spring has negligible effect on these finite states.
    # The ordinary unnormalized RK4 sum/product overflows even though
    # position and velocity after the actual step remain representable.
    parameters = OscillatorParameters(1.0, 1e-308, 0.0)
    initial = State(0.0, velocity)
    advanced = rk4_step(0.0, initial, parameters, step)
    assert advanced.position == pytest.approx(velocity * step, rel=1e-15)
    assert advanced.velocity == velocity
    trajectory = simulate(parameters, initial, step, step)
    assert trajectory[-1].position == advanced.position
    assert trajectory[-1].velocity == advanced.velocity
