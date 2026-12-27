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

The command prints truth parameters, the selected fit, training error, chronological split boundary, and holdout metrics. Fit diagnostics report the number of distinct candidates, exact ties in computed training RMSE, and the runner-up RMSE; these are grid-search diagnostics, not statistical confidence intervals. Each simulation is limited to one million integration steps by default to prevent accidentally allocating huge trajectories. Use a larger step or shorter duration for oversized CLI requests; the Python simulator accepts an explicit `max_steps` for intentional larger runs.

## Validation

GitHub Actions checks Ruff, strict mypy, pytest, package building, and the CLI on Python 3.11 and Python 3.12.

## Project status

This foundation is on the codex/physicalalpha-foundation branch with a draft pull request for review.
