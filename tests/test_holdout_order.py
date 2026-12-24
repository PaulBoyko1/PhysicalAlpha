import pytest

from physicalalpha.domain import Observation, OscillatorParameters, State
from physicalalpha.experiment import evaluate_holdout


@pytest.mark.parametrize(
    ("training_times", "holdout_times", "message"),
    [
        ([0.0, 0.1, 0.1], [0.2, 0.3], "training observations"),
        ([0.2, 0.1], [0.3, 0.4], "training observations"),
        ([0.0, 0.1], [0.3, 0.2], "holdout observations"),
        ([0.0, 0.1], [0.2, 0.2], "holdout observations"),
        ([0.0, 0.2], [0.2, 0.3], "after training"),
    ],
)
def test_evaluate_holdout_rejects_invalid_chronology(
    training_times: list[float], holdout_times: list[float], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        evaluate_holdout(
            OscillatorParameters(1.0, 4.0, 0.3),
            initial_state=State(1.0, 0.0),
            training=[Observation(time, 1.0) for time in training_times],
            holdout=[Observation(time, 1.0) for time in holdout_times],
            time_step=0.02,
        )
