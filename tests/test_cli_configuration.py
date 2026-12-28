import json
import subprocess
import sys

import pytest


def test_cli_supports_reproducible_out_of_grid_truth_and_custom_sampling() -> None:
    command = [
        sys.executable, "-m", "physicalalpha",
        "--duration", "3", "--noise-std", "0.02", "--seed", "17",
        "--truth-stiffness", "3.25", "--truth-damping", "0.15",
        "--stiffness-candidates", "3.0", "3.5",
        "--damping-candidates", "0.1", "0.2",
        "--observation-stride", "4", "--train-fraction", "0.6",
    ]
    result = json.loads(subprocess.check_output(command, text=True))
    assert result["truth"] == {"stiffness": 3.25, "damping": 0.15}
    settings = result["experiment"]
    assert settings["stiffness_candidates"] == [3.0, 3.5]
    assert settings["damping_candidates"] == [0.1, 0.2]
    assert settings["observation_stride"] == 4
    assert settings["train_fraction"] == 0.6
    assert result["fit"]["stiffness"] in settings["stiffness_candidates"]
    assert result["fit"]["damping"] in settings["damping_candidates"]
    assert result["fit"]["candidate_count"] == 4
    # 151 simulated states, every 4th plus final = 39 observations, 23 training.
    assert result["fit"]["training_count"] == 23
    assert result["holdout"]["count"] == 16
    assert json.loads(subprocess.check_output(command, text=True)) == result


@pytest.mark.parametrize(
    ("arguments", "expected_error"),
    [
        (["--truth-stiffness", "0"], "stiffness must be positive"),
        (["--truth-damping", "-1"], "damping cannot be negative"),
        (["--stiffness-candidates", "0", "3"], "stiffness candidates"),
        (["--damping-candidates", "-1"], "damping candidates"),
        (["--observation-stride", "0"], "stride must be positive"),
        (["--train-fraction", "1"], "train_fraction"),
    ],
)
def test_cli_rejects_invalid_custom_study_inputs(
    arguments: list[str], expected_error: str
) -> None:
    result = subprocess.run(
        [sys.executable, "-m", "physicalalpha", *arguments],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 2
    assert expected_error in result.stderr
    assert "Traceback" not in result.stderr
    assert not result.stdout
