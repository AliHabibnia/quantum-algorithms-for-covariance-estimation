"""Row-energy screen, oracle threshold margin and mean-estimation precision for the factor panels."""
import csv

import numpy as np
from scipy.linalg import cholesky, solve_triangular

from decision_accuracy import CUTOFF, FACTOR_VARIANCES, ID, covariance_loss, leading_eigenpairs, long_only_ratio
from factor_iteration import BASE_TOL, K, P, REPLICATIONS, SEEDS, STRENGTHS, T, panel
from portfolio_comparison import read_reference, save_csv
from portfolio_iteration import assemble
from portfolio_tables import DATA


def product_trace(x, sample):
    """Trace of covariance of the T equiprobable upper-triangular product vectors."""
    row_squares = x**2
    second_moment = 0.5 * (T / (T - 1))**2 * np.mean(row_squares.sum(axis=1)**2 + (row_squares**2).sum(axis=1))
    squared_mean = 0.5 * (np.sum(sample**2) + np.sum(sample.diagonal()**2))
    return second_moment - squared_mean


def direct_trace(x):
    i, j = np.triu_indices(P)
    total = 0.0
    for start in range(0, len(i), 1024):
        chunk = slice(start, start + 1024)
        products = (T / (T - 1)) * x[:, i[chunk]] * x[:, j[chunk]]
        total += products.var(axis=0, ddof=0).sum()
    return total


def screen(correlation, strength, rep, multiplier):
    cutoff = multiplier * CUTOFF
    small = np.abs(correlation) < cutoff
    small_squared = np.where(small, correlation**2, 0.)
    row_norms = np.sqrt(small_squared.sum(axis=1))
    return dict(strength=strength, rep=rep, multiplier=multiplier, cutoff=cutoff,
                max_row_norm=max(row_norms), min_row_norm=min(row_norms),
                max_row_pass=int(max(row_norms) < cutoff / 2),
                fraction_rows_passing=np.mean(row_norms < cutoff / 2),
                fraction_offdiag_small=small.sum() / (P * (P - 1)),
                fraction_squared_offdiag_mass_small=small_squared.sum() / (np.sum(correlation**2) - P),
                max_large_entries_per_row=max((~small).sum(axis=1)))


def main():
    with (DATA / "decision_accuracy_panels.csv").open(newline="") as stream:
        records = {(float(r["strength"]), int(r["rep"])): r for r in csv.DictReader(stream)}
    correlation = .33 / (1 + .33**2)
    residual_truth = ID + correlation * (np.eye(P, k=1) + np.eye(P, k=-1))
    screens, certificates, traces = [], [], []
    dimension = P * (P + 1) // 2
    for strength, seed in zip(STRENGTHS, SEEDS["bounded"]):
        rng = np.random.default_rng(seed)
        reference = read_reference(strength)
        for rep in range(1, REPLICATIONS + 1):
            x, loadings = panel(rng, "bounded", strength)
            rng.standard_normal((P, K))  # Consume the common starting block.
            sample = x.T @ x / (T - 1)
            trace = product_trace(x, sample)
            if rep == 1:
                np.testing.assert_allclose(trace, direct_trace(x), rtol=1e-12)
            precision = np.sqrt(trace) * np.log(dimension / .05) / BASE_TOL
            traces.append(dict(strength=strength, rep=rep, trace_sigma_y=trace,
                               dimension=dimension, failure_probability=.05, precision_parameter=precision))
            values, basis = leading_eigenpairs(sample)
            common = (basis * values) @ basis.T
            residual = sample - common
            scales = np.sqrt(residual.diagonal())
            empirical_correlation = residual / np.outer(scales, scales)
            np.fill_diagonal(empirical_correlation, 1.)
            for multiplier in (1., 1.5):
                screens.append(screen(empirical_correlation, strength, rep, multiplier))

            two_smallest = np.partition(scales, 1)[:2]
            minimum_threshold = CUTOFF * np.prod(two_smallest)
            g = np.max(abs(residual - residual_truth))
            certifying_multiplier = 2 * g / minimum_threshold
            record = records[strength, rep]
            np.testing.assert_allclose(certifying_multiplier, float(record["margin_ratio"]))
            for setting, multiplier in (("panel_minimum", np.nextafter(certifying_multiplier, np.inf)),
                                        ("fixed_four", 4.), ("fixed_5p67", 5.67)):
                estimate, thresholded, _ = assemble(sample, common, multiplier * CUTOFF)
                count = np.count_nonzero(np.triu(thresholded, 1))
                if count == 0:
                    np.testing.assert_allclose(estimate, common + np.diag(residual.diagonal()), rtol=0, atol=2e-14)
                    loss, risk = float(record["loss_diagonal"]), float(record["risk_diagonal"])
                else:
                    truth = (loadings * FACTOR_VARIANCES) @ loadings.T + residual_truth
                    whitener = solve_triangular(cholesky(truth, lower=True), ID, lower=True)
                    loss = covariance_loss(estimate, truth, whitener)
                    risk = long_only_ratio(estimate, truth, float(reference[rep, "exact"]["long_only_oracle"]))
                certificates.append(dict(strength=strength, rep=rep, setting=setting, multiplier=multiplier,
                                         panel_minimum=certifying_multiplier, margin_holds=int(multiplier >= certifying_multiplier),
                                         retained_offdiag_pairs=count, loss=loss, risk_ratio=risk))
    save_csv("residual_screening.csv", screens)
    save_csv("residual_certificates.csv", certificates)
    save_csv("product_trace.csv", traces)


if __name__ == "__main__":
    main()
