import json
import subprocess
import sys


def test_cli_reports_replayable_synthetic_configuration() -> None:
    command = [
        sys.executable, "-m", "physicalalpha", "--duration", "6",
        "--step", "0.03", "--noise-std", "0.04", "--seed", "123",
    ]
    result = json.loads(subprocess.check_output(command, text=True))
    settings = result["experiment"]
    assert settings["kind"] == "synthetic_damped_oscillator"
    assert settings["duration"] == 6
    assert settings["simulation_step"] == 0.03
    assert settings["noise_std"] == 0.04
    assert settings["seed"] == 123
    assert settings["observation_stride"] == 5
    assert settings["train_fraction"] == 0.65
    assert settings["mass"] == 1.0
    assert settings["initial_position"] == 1.0
    assert settings["initial_velocity"] == 0.0
    assert settings["drive_amplitude"] == 0.0
    assert settings["drive_frequency"] == 0.0
    assert result["fit"]["stiffness"] in settings["stiffness_candidates"]
    assert result["fit"]["damping"] in settings["damping_candidates"]
    assert json.loads(subprocess.check_output(command, text=True)) == result
