"""Numerically stable shared experiment error metrics."""

from __future__ import annotations

from collections.abc import Sequence
from math import fsum, isfinite, sqrt


class UnrepresentableRMSE(ValueError):
    """A finite residual series has an RMSE beyond floating-point range."""


def root_mean_squared_error(actual: Sequence[float], predicted: Sequence[float]) -> float:
    if not actual or len(actual) != len(predicted):
        raise ValueError("actual and predicted series must have the same non-zero length")
    if not all(isfinite(value) for series in (actual, predicted) for value in series):
        raise ValueError("actual and predicted series must be finite")
    residuals = [left - right for left, right in zip(actual, predicted, strict=True)]
    factor = 1.0
    if not all(isfinite(residual) for residual in residuals):
        # Opposite, near-limit values may overflow on subtraction even when
        # the resulting RMSE is representable. Halve before subtracting.
        residuals = [left / 2 - right / 2 for left, right in zip(actual, predicted, strict=True)]
        factor = 2.0
    scale = max(abs(residual) for residual in residuals)
    if scale == 0:
        return 0.0
    relative_mse = fsum((residual / scale) ** 2 for residual in residuals) / len(residuals)
    result = scale * sqrt(relative_mse) * factor
    if not isfinite(result):
        raise UnrepresentableRMSE("RMSE is outside the representable floating-point range")
    return result

