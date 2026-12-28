import pytest

from physicalalpha.domain import OscillatorParameters, Sample
from physicalalpha.simulation import mechanical_energy


@pytest.mark.parametrize(
    ("coefficient", "state_value", "expected"),
    [(1e-200, 1e200, 1e200), (1e200, 1e-200, 1e-200)],
)
def test_energy_preserves_representable_scaled_quadratic_values(
    coefficient: float, state_value: float, expected: float
) -> None:
    result = mechanical_energy(
        Sample(0.0, state_value, -state_value),
        OscillatorParameters(coefficient, coefficient, 0.0),
    )
    assert result == pytest.approx(expected, rel=1e-15, abs=0)


@pytest.mark.parametrize(
    ("coefficient", "state_value"),
    [(1e200, 1e200), (1e308, 1.4)],
)
def test_energy_rejects_unrepresentable_component_or_total(
    coefficient: float, state_value: float
) -> None:
    with pytest.raises(ValueError, match="mechanical energy"):
        mechanical_energy(
            Sample(0.0, state_value, state_value),
            OscillatorParameters(coefficient, coefficient, 0.0),
        )
