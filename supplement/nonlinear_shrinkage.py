"""Analytical nonlinear shrinkage for the centred p > n panels (Ledoit and Wolf, 2020)."""
import csv

import numpy as np
from scipy.linalg import cholesky, eigh, solve_triangular

from decision_accuracy import FACTOR_VARIANCES, ID, covariance_loss, long_only_ratio, spread_variances
from factor_iteration import K, P, REPLICATIONS, SEEDS, STRENGTHS, T, panel
from portfolio_comparison import read_reference, save_csv
from portfolio_tables import DATA


EDGE = np.sqrt(5.0)


def kernel(u):
    """Epanechnikov kernel with unit variance."""
    return 0.75 / EDGE * np.maximum(0, 1 - u**2 / 5)


def hilbert(u):
    """Hilbert transform of the kernel, including its continuous boundary values."""
    with np.errstate(divide="ignore", invalid="ignore"):
        correction = (0.75 / EDGE / np.pi) * (1 - u**2 / 5) * np.log(np.abs((EDGE - u) / (EDGE + u)))
    result = -0.3 * u / np.pi + np.where(abs(u) == EDGE, 0, correction)
    # Outside the support, the kernel-moment expansion avoids cancellation.
    far = np.abs(u) > 8
    reciprocal = 1 / u[far]
    series = np.ones_like(reciprocal)
    for j in range(1, 16):
        series += 3 * (5 * reciprocal**2)**j / ((2*j + 1) * (2*j + 3))
    result[far] = -reciprocal * series / np.pi
    return result


def analytical(sample, degrees):
    """Appendix C singular-case correction for p > degrees, common null-space value."""
    dimension = len(sample)
    eigenvalues, eigenvectors = eigh(sample, driver="evd")
    nullity = dimension - degrees
    assert nullity > 0 and max(abs(eigenvalues[:nullity])) < 1e-10
    positive = eigenvalues[nullity:]
    assert min(positive) > 0
    bandwidth = degrees ** (-1 / 3)
    assert EDGE * bandwidth < 1  # Keeps the smoothing kernels clear of zero.
    widths = bandwidth * positive
    distances = (positive[:, None] - positive) / widths
    density = np.mean(kernel(distances) / widths, axis=1)
    transform = np.mean(hilbert(distances) / widths, axis=1)
    log_ratio = np.log((1 + EDGE * bandwidth) / (1 - EDGE * bandwidth))
    coefficient = 0.3 / bandwidth**2 + (0.75 / (EDGE * bandwidth)) * (1 - 1 / (5 * bandwidth**2)) * log_ratio
    transform_at_zero = np.mean(1 / positive) * coefficient / np.pi
    null_value = degrees / (nullity * np.pi * transform_at_zero)
    corrected = 1 / (np.pi**2 * positive * (density**2 + transform**2))
    basis = eigenvectors[:, nullity:]
    return null_value * np.eye(dimension) + (basis * (corrected - null_value)) @ basis.T


def main():
    with (DATA / "decision_accuracy_panels.csv").open(newline="") as stream:
        decisions = {(float(r["strength"]), int(r["rep"])): r for r in csv.DictReader(stream)}
    correlation = 0.33 / (1 + 0.33**2)
    residual = ID + correlation * (np.eye(P, k=1) + np.eye(P, k=-1))
    results = []
    for strength, seed in zip(STRENGTHS, SEEDS["bounded"]):
        rng = np.random.default_rng(seed)
        reference = read_reference(strength)
        for rep in range(1, REPLICATIONS + 1):
            x, loadings = panel(rng, "bounded", strength)
            rng.standard_normal((P, K))  # Same panel stream as the block iteration.
            truth = (loadings * FACTOR_VARIANCES) @ loadings.T + residual
            sample = x.T @ x / (T - 1)
            estimate = analytical(sample, T - 1)
            whitener = solve_triangular(cholesky(truth, lower=True), ID, lower=True)
            oracle = float(reference[rep, "exact"]["long_only_oracle"])
            np.testing.assert_allclose(covariance_loss(sample, truth, whitener),
                                       float(decisions[strength, rep]["loss_sample"]), rtol=1e-10)
            results.append(dict(strength=strength, rep=rep, loss=covariance_loss(estimate, truth, whitener),
                                risk_ratio=long_only_ratio(estimate, truth, oracle),
                                spread_pct=100*np.median(abs(spread_variances(estimate) / spread_variances(truth) - 1))))
    save_csv("nonlinear_panels.csv", results)


if __name__ == "__main__":
    main()
