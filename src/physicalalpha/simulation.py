"""Numerical simulation and observation helpers."""

from __future__ import annotations

from bisect import bisect_left
from collections.abc import Sequence
from fractions import Fraction
from math import frexp, fsum, isfinite, ldexp, sin
from random import Random

from physicalalpha.domain import Observation, OscillatorParameters, Sample, State


class NumericalSimulationError(ValueError):
    """The integrator cannot represent a finite trajectory for these inputs."""


def _require_positive(name: str, value: float) -> None:
    if not isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive")


def acceleration(time: float, state: State, parameters: OscillatorParameters) -> float:
    """Return acceleration implied by the damped, driven oscillator equation."""

    # A zero forcing amplitude contributes exactly zero regardless of phase.
    # Avoid evaluating a potentially unrepresentable frequency-time product.
    drive = 0.0
    if parameters.drive_amplitude != 0.0 and parameters.drive_frequency != 0.0:
        drive = parameters.drive_amplitude * sin(parameters.drive_frequency * time)
    restoring_force = parameters.stiffness * state.position
    damping_force = parameters.damping * state.velocity
    net_force = drive - restoring_force - damping_force
    if isfinite(net_force):
        return net_force / parameters.mass
    # Extreme coefficients can overflow the individual forces even when
    # their net acceleration is finite. Preserve normal floating-point
    # arithmetic on the fast path; compute the rare fallback exactly.
    return float(
        (
            Fraction(drive)
            - Fraction(parameters.stiffness) * Fraction(state.position)
            - Fraction(parameters.damping) * Fraction(state.velocity)
        )
        / Fraction(parameters.mass)
    )


def _derivative(
    time: float,
    state: State,
    parameters: OscillatorParameters,
) -> tuple[float, float]:
    return state.velocity, acceleration(time, state, parameters)


def _rk4_increment(step: float, k1: float, k2: float, k3: float, k4: float) -> float:
    """Keep the usual arithmetic, but avoid overflow before RK4 normalization."""
    weighted = step * (k1 + 2 * k2 + 2 * k3 + k4)
    if isfinite(weighted):
        return weighted / 6
    # The weighted average can be finite even when the unnormalized sum or
    # its product with step is not. Normalize first only in that case.
    return step * fsum((k1 / 6, k2 / 3, k3 / 3, k4 / 6))


def rk4_step(
    time: float,
    state: State,
    parameters: OscillatorParameters,
    time_step: float,
) -> State:
    """Advance position and velocity by one fourth-order Runge-Kutta step."""

    _require_positive("time_step", time_step)
    k1_position, k1_velocity = _derivative(time, state, parameters)
    k2_state = State(
        position=state.position + 0.5 * time_step * k1_position,
        velocity=state.velocity + 0.5 * time_step * k1_velocity,
    )
    k2_position, k2_velocity = _derivative(time + 0.5 * time_step, k2_state, parameters)
    k3_state = State(
        position=state.position + 0.5 * time_step * k2_position,
        velocity=state.velocity + 0.5 * time_step * k2_velocity,
    )
    k3_position, k3_velocity = _derivative(time + 0.5 * time_step, k3_state, parameters)
    k4_state = State(
        position=state.position + time_step * k3_position,
        velocity=state.velocity + time_step * k3_velocity,
    )
    k4_position, k4_velocity = _derivative(time + time_step, k4_state, parameters)

    return State(
        position=state.position
        + _rk4_increment(time_step, k1_position, k2_position, k3_position, k4_position),
        velocity=state.velocity
        + _rk4_increment(time_step, k1_velocity, k2_velocity, k3_velocity, k4_velocity),
    )


def simulate(
    parameters: OscillatorParameters,
    initial_state: State,
    duration: float,
    time_step: float,
    *,
    max_steps: int = 1_000_000,
) -> tuple[Sample, ...]:
    """Simulate through an exact final duration within the integration step budget.

    The returned trajectory contains at most max_steps + 1 samples, including
    its initial state. Larger educational runs can explicitly raise the budget.
    """

    _require_positive("duration", duration)
    _require_positive("time_step", time_step)
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps <= 0:
        raise ValueError("max_steps must be a positive integer")
    if duration > max_steps * time_step:
        raise ValueError("simulation exceeds max_steps; increase time_step or reduce duration")

    time = 0.0
    state = initial_state
    samples = [Sample(time=time, position=state.position, velocity=state.velocity)]
    while time < duration:
        # Derive each sample time from the step index, not cumulative rounded
        # increments. The last step may be shorter to reach duration exactly.
        next_time = min(duration, len(samples) * time_step)
        if next_time <= time:
            raise ValueError("time_step cannot advance simulation time")
        try:
            state = rk4_step(time, state, parameters, next_time - time)
        except (OverflowError, ValueError) as error:
            # Inputs and the actual step width have already been validated.
            # Distinguish a numerical trajectory failure from caller errors.
            raise NumericalSimulationError(
                "integration produced a nonfinite state; reduce time_step or revise parameters"
            ) from error
        time = next_time
        samples.append(Sample(time=time, position=state.position, velocity=state.velocity))
    return tuple(samples)


def observe(
    trajectory: Sequence[Sample],
    *,
    stride: int = 1,
    noise_std: float = 0.0,
    seed: int | None = None,
    include_endpoint: bool = False,
) -> tuple[Observation, ...]:
    """Sample every stride-th state, optionally preserving the final time."""

    if not trajectory:
        raise ValueError("trajectory cannot be empty")
    if isinstance(stride, bool) or not isinstance(stride, int) or stride <= 0:
        raise ValueError("stride must be positive integer")
    # Validate the input before striding: a discarded sample can hide a
    # duplicated or reversed timestamp.
    if any(
        trajectory[index - 1].time >= trajectory[index].time
        for index in range(1, len(trajectory))
    ):
        raise ValueError("trajectory must be strictly chronological")
    if not isfinite(noise_std) or noise_std < 0:
        raise ValueError("noise_std must be finite and non-negative")

    generator = Random(seed)
    observations = [
        Observation(
            time=sample.time,
            position=sample.position + generator.gauss(0.0, noise_std),
        )
        for sample in trajectory[::stride]
    ]
    if include_endpoint and (len(trajectory) - 1) % stride:
        final = trajectory[-1]
        observations.append(
            Observation(time=final.time, position=final.position + generator.gauss(0.0, noise_std))
        )
    return tuple(observations)


def interpolate_position(trajectory: Sequence[Sample], time: float) -> float:
    """Interpolate a position in a strictly chronological simulated trajectory."""

    if not trajectory:
        raise ValueError("trajectory cannot be empty")
    if not isfinite(time):
        raise ValueError("time must be finite")
    if time < trajectory[0].time or time > trajectory[-1].time:
        raise ValueError("time is outside the simulated trajectory")

    index = bisect_left(trajectory, time, key=lambda sample: sample.time)
    right = trajectory[index]
    if right.time == time:
        return right.position
    left = trajectory[index - 1]
    fraction = (time - left.time) / (right.time - left.time)
    # A weighted sum avoids overflow when endpoints have opposite signs.
    return (1 - fraction) * left.position + fraction * right.position


def _quadratic_energy(coefficient: float, value: float) -> float:
    """Evaluate coefficient * value ** 2 / 2 without premature overflow."""
    coefficient_mantissa, coefficient_exponent = frexp(coefficient)
    value_mantissa, value_exponent = frexp(value)
    mantissa = 0.5 * coefficient_mantissa * value_mantissa**2
    return ldexp(mantissa, coefficient_exponent + 2 * value_exponent)


def mechanical_energy(sample: Sample, parameters: OscillatorParameters) -> float:
    """Return kinetic plus spring potential energy, excluding external work."""

    try:
        kinetic = _quadratic_energy(parameters.mass, sample.velocity)
        potential = _quadratic_energy(parameters.stiffness, sample.position)
    except OverflowError as error:
        raise ValueError(
            "mechanical energy is outside the representable floating-point range"
        ) from error
    energy = kinetic + potential
    if not isfinite(energy):
        raise ValueError("mechanical energy is outside the representable floating-point range")
    return energy
