import pytest

from physicalalpha.domain import Observation, OscillatorParameters, State
from physicalalpha.fitting import ParameterGrid, fit_oscillator
from physicalalpha.simulation import observe, simulate


def test_training_mse_avoids_overflow_of_sum_before_averaging() -> None:
    observations = [Observation(index * 0.1, 1e154) for index in range(3)]
    result = fit_oscillator(
        observations,
        initial_state=State(0.0, 0.0),
        time_step=0.1,
        mass=1.0,
        grid=ParameterGrid((2.0,), (0.3,)),
    )
    assert result.training_mse == pytest.approx(1e308, rel=1e-15)


def test_training_candidate_selection_survives_underflow_of_squared_residuals() -> None:
    initial_state = State(1e-200, 0.0)
    observations = observe(
        simulate(OscillatorParameters(1.0, 4.0, 0.3), initial_state, 0.4, 0.1)
    )
    result = fit_oscillator(
        observations,
        initial_state=initial_state,
        time_step=0.1,
        mass=1.0,
        grid=ParameterGrid((2.0, 4.0), (0.3,)),
    )
    assert result.parameters.stiffness == 4.0
    assert result.training_mse == 0.0


def test_training_rejects_truly_unrepresentable_mse() -> None:
    observations = [Observation(index * 0.1, 1e200) for index in range(3)]
    with pytest.raises(ValueError, match="training MSE"):
        fit_oscillator(
            observations,
            initial_state=State(0.0, 0.0),
            time_step=0.1,
            mass=1.0,
            grid=ParameterGrid((2.0,), (0.3,)),
        )
