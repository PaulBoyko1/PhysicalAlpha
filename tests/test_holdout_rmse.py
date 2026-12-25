import pytest

from physicalalpha.domain import Observation, OscillatorParameters, State
from physicalalpha.experiment import evaluate_holdout


@pytest.mark.parametrize("magnitude", [1e200, 1e-200])
def test_holdout_rmse_avoids_intermediate_square_overflow_and_underflow(
    magnitude: float,
) -> None:
    metrics = evaluate_holdout(
        OscillatorParameters(1.0, 4.0, 0.3),
        initial_state=State(0.0, 0.0),
        training=[Observation(0.0, 0.0)],
        holdout=[Observation(0.2, magnitude), Observation(0.3, -magnitude)],
        time_step=0.02,
    )
    assert metrics.model_rmse == pytest.approx(magnitude, rel=1e-15, abs=0)
    assert metrics.persistence_rmse == pytest.approx(magnitude, rel=1e-15, abs=0)


def test_holdout_rmse_can_represent_result_with_unrepresentable_residual() -> None:
    metrics = evaluate_holdout(
        OscillatorParameters(1.0, 4.0, 0.3),
        initial_state=State(0.0, 0.0),
        training=[Observation(0.0, -1e308)],
        holdout=[
            Observation(0.1, 1e308), Observation(0.2, -1e308),
            Observation(0.3, -1e308), Observation(0.4, -1e308),
        ],
        time_step=0.02,
    )
    assert metrics.model_rmse == pytest.approx(1e308)
    assert metrics.persistence_rmse == pytest.approx(1e308)


def test_holdout_reports_clear_error_for_unrepresentable_rmse() -> None:
    with pytest.raises(ValueError, match="representable"):
        evaluate_holdout(
            OscillatorParameters(1.0, 4.0, 0.3),
            initial_state=State(0.0, 0.0),
            training=[Observation(0.0, -1e308)],
            holdout=[Observation(0.1, 1e308)],
            time_step=0.02,
        )
