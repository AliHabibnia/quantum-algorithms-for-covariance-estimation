"""Population loss and minimum-variance decisions on the bounded-loading panels.

Run all cells with python supplement/portfolio_iteration.py, or pass one strength.
The archived first crossings and the sample errors check the panel and its start.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.linalg import cholesky, cho_solve, eigh, eigvalsh, solve_triangular
from scipy.optimize import nnls

from factor_iteration import P, T, K, BASE_TOL, REPLICATIONS, SEEDS, STRENGTHS, panel

SUPPLEMENT = Path(__file__).resolve().parent
PD_TOL = 1e-8
SCALE_FLOOR = 1e-12
LAST_UPDATE = 14


def long_only_weights(factor):
    # The minimum along a ray through a unit-budget portfolio of variance v
    # has loss v/(1+v) in this augmented nonnegative least-squares problem.
    budget = np.ones(factor.shape[1])
    system = np.vstack((factor, budget))
    rhs = np.zeros(system.shape[0])
    rhs[-1] = 1.0
    ray, _ = nnls(system, rhs, maxiter=10000)
    return ray / ray.sum()


def budget_weights(lower, budget):
    weights = cho_solve((lower, True), budget, check_finite=False)
    return weights / weights.sum()


def simplex_gap(matrix, weights):
    gradient_half = matrix @ weights
    objective = weights @ gradient_half
    assert weights.min() >= -1e-12 and np.isclose(weights.sum(), 1.0)
    return 2 * (objective - gradient_half.min()) / objective


def symmetric_norm(matrix):
    values = eigvalsh(matrix, check_finite=False, driver="evd")
    return max(abs(values[0]), abs(values[-1]))


def common_components(x, sample, basis, reference, first_hit):
    for update in range(max(LAST_UPDATE, first_hit) + 1):
        common = (basis @ (basis.T @ (sample @ basis))) @ basis.T
        entry = np.abs(common - reference).max() / BASE_TOL
        if update <= first_hit:
            assert (entry <= 1) == (update == first_hit)
        yield update, common, entry
        basis = np.linalg.qr(x.T @ (x @ basis) / (T - 1))[0]
    yield "exact", reference, 0.
    yield "sample", None, np.nan


def assemble(sample, common, cutoff):
    raw = sample - common
    diagonal = np.diag(raw)
    clipped = int(np.count_nonzero(diagonal <= SCALE_FLOOR))
    sd = np.sqrt(np.maximum(diagonal, SCALE_FLOOR))
    removed = np.where(np.abs(raw) < cutoff * np.outer(sd, sd), -raw, 0.)
    np.fill_diagonal(removed, 0.)
    return sample + removed, raw + removed, clipped


def run(strength):
    seed = SEEDS["bounded"][STRENGTHS.index(strength)]
    rng = np.random.default_rng(seed)
    budget, unit = np.ones(P), np.eye(P)
    cutoff = BASE_TOL + 1 / np.sqrt(P)
    corr = .33 / (1 + .33**2)
    residual_cov = unit + corr * (np.eye(P, k=1) + np.eye(P, k=-1))
    factor_variances = np.array([1., .6, .3])
    with (SUPPLEMENT / "factor_panels.csv").open() as source:
        targets = [row for row in csv.DictReader(source)
                   if row["design"] == "bounded" and float(row["strength"]) == strength]
    assert len(targets) == REPLICATIONS
    rows = []
    for rep, archived in enumerate(targets, start=1):
        x, loadings = panel(rng, "bounded", strength)
        sample = x.T @ x / (T - 1)
        start = np.linalg.qr(rng.standard_normal((P, K)))[0]
        values, vectors = eigh(sample, subset_by_index=(P-K, P-1), check_finite=False)
        reference = (vectors * values) @ vectors.T
        population = (loadings * factor_variances) @ loadings.T + residual_cov
        lower = cholesky(population, lower=True, check_finite=False)
        whitener = solve_triangular(lower, unit, lower=True, check_finite=False)
        precision = cho_solve((lower, True), unit, check_finite=False)
        oracle = budget_weights(lower, budget)
        opt_unrestricted = oracle @ (population @ oracle)
        oracle_lo = oracle if oracle.min() >= 0. else long_only_weights(lower.T)
        opt_long = oracle_lo @ (population @ oracle_lo)
        assert simplex_gap(population, oracle_lo) < 1e-6
        sample_error = np.abs(sample - population).max()
        assert np.isclose(sample_error / BASE_TOL, float(archived["pilot_cov_raw_multiple"]), rtol=2e-11)
        first_hit = int(archived["common"])
        for label, common, entry in common_components(x, sample, start, reference, first_hit):
            constants = (1., 1.5) if label in (2, 3, "exact") else (1.,)
            for constant in constants:
                clipped, residual_error = 0, np.nan
                if common is None:
                    estimate = sample
                else:
                    estimate, residual, clipped = assemble(sample, common, constant * cutoff)
                    residual_error = symmetric_norm(residual - residual_cov)
                error = estimate - population
                loss = np.linalg.norm(whitener @ error @ whitener.T, "fro") / np.sqrt(P)
                try:
                    cholesky(estimate - PD_TOL * unit, lower=True, check_finite=False)
                    is_pd = True
                except np.linalg.LinAlgError:
                    is_pd = False
                inverse_error, gmv_ratio, long_ratio, rel_gap = (np.nan,) * 4
                weights = None
                if is_pd:
                    chol = cholesky(estimate, lower=True, check_finite=False)
                    inverse_error = symmetric_norm(cho_solve((chol, True), unit, check_finite=False) - precision)
                    gmv = budget_weights(chol, budget)
                    gmv_ratio = gmv @ (population @ gmv) / opt_unrestricted
                    weights = gmv if gmv.min() >= 0. else long_only_weights(chol.T)
                elif label == "sample":
                    weights = long_only_weights(x / np.sqrt(T - 1))
                if weights is not None:
                    long_ratio = weights @ (population @ weights) / opt_long
                    rel_gap = simplex_gap(estimate, weights)
                    assert rel_gap < 1e-6
                rows.append(dict(strength=strength, rep=rep, threshold_constant=constant, iterate=label,
                                 first_entry=int(label == first_hit), entry_in_b=entry, clipped_scales=clipped,
                                 positive_definite=int(is_pd), relative_frobenius=loss,
                                 max_entry=np.abs(error).max(), residual_operator=residual_error,
                                 full_inverse_operator=inverse_error, unrestricted_variance_ratio=gmv_ratio,
                                 long_only_variance_ratio=long_ratio, relative_duality_gap=rel_gap,
                                 long_only_oracle=opt_long, unrestricted_oracle=opt_unrestricted,
                                 sample_excess_bound_ratio=2*sample_error/opt_long))
    with (SUPPLEMENT / f"portfolio_panels_{strength:g}.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("strength", nargs="?", type=float, choices=STRENGTHS)
    strength = parser.parse_args().strength
    for condition in STRENGTHS if strength is None else (strength,):
        run(condition)
