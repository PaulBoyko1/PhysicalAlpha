from math import cos, exp, sin, sqrt

import pytest

from physicalalpha.domain import OscillatorParameters, State
from physicalalpha.simulation import simulate


@pytest.mark.parametrize("damping", [0.0, 1.0, 4.0, 5.0])
def test_free_oscillator_agrees_with_analytic_solution(damping: float) -> None:
    """Independent exact solutions exercise phase and amplitude, not just energy."""
    time = 1.0
    # m=1, k=4, initial displacement=1, initial velocity=0.
    gamma = damping / 2
    if gamma < 2:
        omega = sqrt(4 - gamma**2)
        position = exp(-gamma * time) * (
            cos(omega * time) + gamma / omega * sin(omega * time)
        )
        velocity = exp(-gamma * time) * (-4 / omega * sin(omega * time))
    elif gamma == 2:
        position = exp(-2 * time) * (1 + 2 * time)
        velocity = -4 * time * exp(-2 * time)
    else:
        root = sqrt(gamma**2 - 4)
        slow, fast = -gamma + root, -gamma - root
        a = -fast / (slow - fast)
        b = slow / (slow - fast)
        position = a * exp(slow * time) + b * exp(fast * time)
        velocity = a * slow * exp(slow * time) + b * fast * exp(fast * time)
    sample = simulate(
        OscillatorParameters(1.0, 4.0, damping),
        State(1.0, 0.0),
        duration=time,
        time_step=0.01,
    )[-1]
    assert sample.position == pytest.approx(position, abs=1e-7)
    assert sample.velocity == pytest.approx(velocity, abs=1e-7)


def test_undamped_oscillator_shows_fourth_order_error_convergence() -> None:
    """Step refinement checks the intended RK4 order against a known solution."""
    duration = 1.0
    # Nonzero initial velocity independently exercises both initial conditions.
    exact_position = cos(2 * duration) + 0.25 * sin(2 * duration)
    exact_velocity = -2 * sin(2 * duration) + 0.5 * cos(2 * duration)
    errors = []
    for step in (0.1, 0.05, 0.025):
        sample = simulate(
            OscillatorParameters(1.0, 4.0, 0.0),
            State(1.0, 0.5),
            duration=duration,
            time_step=step,
        )[-1]
        errors.append(abs(sample.position - exact_position) + abs(sample.velocity - exact_velocity))
    # Halving the step should reduce fourth-order global error by about 16;
    # broad bounds avoid asserting an implementation-specific roundoff pattern.
    assert 12 < errors[0] / errors[1] < 20
    assert 12 < errors[1] / errors[2] < 20
