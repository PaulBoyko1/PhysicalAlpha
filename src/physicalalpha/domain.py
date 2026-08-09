"""Typed physical quantities used by the simulator and evaluator."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite


def _require_finite(name: str, value: float) -> None:
    if not isfinite(value):
        raise ValueError(f"{name} must be finite")


@dataclass(frozen=True)
class OscillatorParameters:
    """Parameters for m*x'' + c*x' + k*x = A*sin(w*t)."""

    mass: float
    stiffness: float
    damping: float
    drive_amplitude: float = 0.0
    drive_frequency: float = 0.0

    def __post_init__(self) -> None:
        for name, value in (
            ("mass", self.mass),
            ("stiffness", self.stiffness),
            ("damping", self.damping),
            ("drive_amplitude", self.drive_amplitude),
            ("drive_frequency", self.drive_frequency),
        ):
            _require_finite(name, value)
        if self.mass <= 0:
            raise ValueError("mass must be positive")
        if self.stiffness <= 0:
            raise ValueError("stiffness must be positive")
        if self.damping < 0:
            raise ValueError("damping cannot be negative")
        if self.drive_amplitude < 0:
            raise ValueError("drive_amplitude cannot be negative")
        if self.drive_frequency < 0:
            raise ValueError("drive_frequency cannot be negative")


@dataclass(frozen=True)
class State:
    """Position and velocity at one instant."""

    position: float
    velocity: float

    def __post_init__(self) -> None:
        _require_finite("position", self.position)
        _require_finite("velocity", self.velocity)


@dataclass(frozen=True)
class Sample:
    """A simulated state with its elapsed time."""

    time: float
    position: float
    velocity: float

    def __post_init__(self) -> None:
        _require_finite("time", self.time)
        _require_finite("position", self.position)
        _require_finite("velocity", self.velocity)
        if self.time < 0:
            raise ValueError("time cannot be negative")


@dataclass(frozen=True)
class Observation:
    """A measured position used for fitting or evaluation."""

    time: float
    position: float

    def __post_init__(self) -> None:
        _require_finite("time", self.time)
        _require_finite("position", self.position)
        if self.time < 0:
            raise ValueError("time cannot be negative")
