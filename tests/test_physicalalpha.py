from math import isclose

import pytest

from physicalalpha.domain import Observation, OscillatorParameters, State
from physicalalpha.experiment import chronological_split, evaluate_holdout
from physicalalpha.fitting import ParameterGrid, fit_oscillator
from physicalalpha.simulation import mechanical_energy, observe, simulate


def test_undamped_unforced_system_preserves_energy() -> None:
    parameters = OscillatorParameters(mass=1.0, stiffness=4.0, damping=0.0)
    trajectory = simulate(
        parameters,
        State(position=1.0, velocity=0.0),
        duration=6.0,
        time_step=0.01,
    )

    initial_energy = mechanical_energy(trajectory[0], parameters)
    final_energy = mechanical_energy(trajectory[-1], parameters)

    assert isclose(final_energy, initial_energy, rel_tol=1e-6)


def test_damping_reduces_mechanical_energy() -> None:
    parameters = OscillatorParameters(mass=1.0, stiffness=4.0, damping=0.4)
    trajectory = simulate(
        parameters,
        State(position=1.0, velocity=0.0),
        duration=8.0,
        time_step=0.01,
    )

    assert mechanical_energy(trajectory[-1], parameters) < mechanical_energy(
        trajectory[0], parameters
    )


def test_invalid_physical_parameters_are_rejected() -> None:
    with pytest.raises(ValueError, match="mass"):
        OscillatorParameters(mass=0.0, stiffness=4.0, damping=0.2)
    with pytest.raises(ValueError, match="damping"):
        OscillatorParameters(mass=1.0, stiffness=4.0, damping=-0.1)


def test_fit_uses_training_window_and_beats_persistence_on_holdout() -> None:
    truth = OscillatorParameters(mass=1.0, stiffness=4.0, damping=0.3)
    initial_state = State(position=1.0, velocity=0.0)
    trajectory = simulate(truth, initial_state, duration=8.0, time_step=0.02)
    observations = observe(trajectory, stride=5, noise_std=0.0, seed=4)
    split = chronological_split(observations, train_fraction=0.65)
    grid = ParameterGrid(stiffnesses=(3.0, 4.0, 5.0), dampings=(0.1, 0.3, 0.5))

    fit = fit_oscillator(
        split.training,
        initial_state=initial_state,
        time_step=0.02,
        mass=1.0,
        grid=grid,
    )
    metrics = evaluate_holdout(
        fit.parameters,
        initial_state=initial_state,
        training=split.training,
        holdout=split.holdout,
        time_step=0.02,
    )

    assert split.training[-1].time < split.holdout[0].time
    assert fit.parameters.stiffness == 4.0
    assert fit.parameters.damping == 0.3
    assert metrics.model_rmse < 1e-4
    assert metrics.model_beats_persistence


def test_split_rejects_time_overlap() -> None:
    observations = (
        Observation(time=0.0, position=1.0),
        Observation(time=0.1, position=0.9),
        Observation(time=0.2, position=0.8),
        Observation(time=0.3, position=0.7),
        Observation(time=0.3, position=0.6),
        Observation(time=0.5, position=0.5),
    )

    with pytest.raises(ValueError, match="strictly chronological"):
        chronological_split(observations)


@pytest.mark.parametrize(
    ("duration", "time_step", "expected_times"),
    (
        (4e-13, 1e-13, [0.0, 1e-13, 2e-13, 3e-13, 4e-13]),
        (0.123456789012345, 0.05, [0.0, 0.05, 0.10, 0.123456789012345]),
        (0.3, 0.1, [0.0, 0.1, 0.2, 0.3]),
    ),
)
def test_simulation_uses_monotone_steps_and_exact_endpoint(
    duration: float, time_step: float, expected_times: list[float]
) -> None:
    trajectory = simulate(
        OscillatorParameters(mass=1.0, stiffness=4.0, damping=0.0),
        State(position=1.0, velocity=0.0),
        duration=duration,
        time_step=time_step,
    )
    times = [sample.time for sample in trajectory]
    assert len(times) == len(expected_times)
    assert times == pytest.approx(expected_times, rel=1e-15, abs=0.0)
    assert times[-1] == duration
    assert all(left < right for left, right in zip(times, times[1:], strict=False))

