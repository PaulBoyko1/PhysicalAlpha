# PhysicalAlpha

PhysicalAlpha is a physics-informed modeling lab for a damped oscillator. It shows how a simple physical model can be simulated, fit, and evaluated without leaking future observations into parameter selection.

**Scope:** the included experiment is synthetic and educational. It is not a claim about real-world trading, forecasting, or causal certainty.

## What it demonstrates

- Typed physical parameters for mass, stiffness, damping, and optional sinusoidal forcing.
- Fourth-order Runge-Kutta integration for the oscillator equation.
- Seeded noisy observations so experiments are reproducible.
- An interpretable grid search across stiffness and damping candidates.
- A strictly chronological training and holdout split.
- Evaluation against a persistence baseline on only post-training observations.
- A JSON command-line report suitable for inspection or automated pipelines.

## The modeling loop

1. State the physical system and the parameters that are allowed to vary.
2. Simulate a trajectory from a known initial state.
3. Build a training window that ends before the holdout window begins.
4. Fit only on the training observations.
5. Evaluate the fitted parameters on untouched later observations.
6. Compare the model with a simpler baseline before treating the added structure as useful.

The evaluator rejects duplicate or unordered timestamps. This protects the chronological contract rather than relying on a convention in the caller.

## Run locally

Install the development tools:

    pip install -e ".[dev]"

Run a deterministic experiment:

    physicalalpha --duration 8 --noise-std 0.01 --seed 7

To study a synthetic oscillator whose true parameters are not in the candidate grid, or change the sampling and training split, run for example:

    physicalalpha --duration 3 --noise-std 0.02 --seed 17 --truth-stiffness 3.25 --truth-damping 0.15 --stiffness-candidates 3.0 3.5 --damping-candidates 0.1 0.2 --observation-stride 4 --train-fraction 0.6

Known physical settings can also be supplied with `--mass`, `--initial-position`, `--initial-velocity`, `--drive-amplitude` and `--drive-frequency` (angular frequency in radians/time unit). These settings are held fixed during fitting; only stiffness and damping are searched. For an educational driven spring example:

    physicalalpha --duration 2 --noise-std 0 --mass 2 --initial-position 0.2 --initial-velocity -0.1 --drive-amplitude 0.7 --drive-frequency 1.5 --truth-stiffness 3 --truth-damping 0.2 --stiffness-candidates 2 3 4 --damping-candidates 0.1 0.2

The selected candidate must come from the supplied grid, so this remains a synthetic approximation experiment rather than a guarantee of parameter recovery. The reported settings allow the run to be reproduced. Use `--fit-step` to simulate the candidate and holdout model on a different numerical time grid from the synthetic truth integration step. This exposes discretization sensitivity instead of relying entirely on the same grid for generation and fitting; it does not prove model accuracy beyond synthetic data. Add `--include-holdout-series` to inspect the exact chronological synthetic observation, simulated position, and persistence-baseline rows used in holdout RMSE. Add `--include-fit-grid` to inspect every distinct candidate in search order with its training-only RMSE and numerical status (failed candidates have a null error). The default JSON stays compact.

The command prints truth parameters, the selected fit, training error, chronological split boundary, and holdout metrics. Fit diagnostics report the number of distinct candidates, exact ties in computed training RMSE, and the runner-up RMSE; these are grid-search diagnostics, not statistical confidence intervals. Candidates whose integration produces nonfinite states are counted separately and excluded from selection; a finite numerical trajectory is not itself proof of accuracy. Each simulation is limited to one million integration steps by default to prevent accidentally allocating huge trajectories. Use a larger step or shorter duration for oversized CLI requests; the Python simulator accepts an explicit `max_steps` for intentional larger runs.

## Validation

GitHub Actions checks Ruff, strict mypy, pytest, package building, and the CLI on Python 3.11 and Python 3.12.

## Project status

This foundation is on the codex/physicalalpha-foundation branch with a draft pull request for review.
