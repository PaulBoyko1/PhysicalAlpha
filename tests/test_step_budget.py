import subprocess
import sys

import pytest

from physicalalpha.domain import OscillatorParameters, State
from physicalalpha.simulation import simulate


def test_simulation_accepts_exact_step_budget_and_partial_final_step() -> None:
    parameters = OscillatorParameters(1.0, 4.0, 0.3)
    initial_state = State(1.0, 0.0)
    for duration in (0.3, 0.25):
        samples = simulate(parameters, initial_state, duration, 0.1, max_steps=3)
        assert len(samples) == 4
        assert samples[-1].time == duration


def test_simulation_rejects_impossible_budget_before_integration() -> None:
    with pytest.raises(ValueError, match="exceeds max_steps"):
        simulate(OscillatorParameters(1.0, 4.0, 0.3), State(1.0, 0.0), 1.0, 1e-300)
    with pytest.raises(ValueError, match="exceeds max_steps"):
        simulate(
            OscillatorParameters(1.0, 4.0, 0.3), State(1.0, 0.0), 0.4, 0.1, max_steps=3
        )


def test_simulation_rejects_nonpositive_budget() -> None:
    with pytest.raises(ValueError, match="positive integer"):
        simulate(
            OscillatorParameters(1.0, 4.0, 0.3), State(1.0, 0.0), 0.4, 0.1, max_steps=0
        )


def test_oversized_cli_simulation_reports_error_promptly() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "physicalalpha", "--duration", "8", "--step", "1e-300"],
        capture_output=True, text=True, timeout=5, check=False,
    )
    assert result.returncode == 2
    assert "exceeds max_steps" in result.stderr
    assert not result.stdout
