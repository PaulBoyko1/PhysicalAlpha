import json
import subprocess
import sys

import pytest


def test_cli_supports_reproducible_driven_spring_with_known_initial_state() -> None:
    command = [
        sys.executable, "-m", "physicalalpha", "--duration", "2", "--noise-std", "0",
        "--mass", "2", "--initial-position", ".2", "--initial-velocity", "-.1",
        "--drive-amplitude", ".7", "--drive-frequency", "1.5",
        "--truth-stiffness", "3", "--truth-damping", ".2",
        "--stiffness-candidates", "2", "3", "4", "--damping-candidates", ".1", ".2",
        "--include-holdout-series",
    ]
    result = json.loads(subprocess.check_output(command, text=True))
    settings = result["experiment"]
    assert settings["mass"] == 2
    assert settings["initial_position"] == 0.2
    assert settings["initial_velocity"] == -0.1
    assert settings["drive_amplitude"] == 0.7
    assert settings["drive_frequency"] == 1.5
    assert result["fit"]["stiffness"] == 3
    assert result["fit"]["damping"] == 0.2
    assert result["fit"]["training_rmse"] == result["holdout"]["model_rmse"] == 0.0
    assert json.loads(subprocess.check_output(command, text=True)) == result


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["--mass", "0"], "mass must be positive"),
        (["--initial-position", "nan"], "position must be finite"),
        (["--initial-velocity", "inf"], "velocity must be finite"),
        (["--drive-amplitude", "-1"], "drive_amplitude cannot be negative"),
        (["--drive-frequency", "-1"], "drive_frequency cannot be negative"),
    ],
)
def test_cli_rejects_invalid_known_physical_settings(arguments: list[str], message: str) -> None:
    result = subprocess.run(
        [sys.executable, "-m", "physicalalpha", *arguments],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 2
    assert message in result.stderr
    assert "Traceback" not in result.stderr
    assert not result.stdout
