"""Compare allocations on banded and paired residuals and generate the decision tables.

Run after decision_accuracy.py and the analytical nonlinear shrinkage calculation.
"""
import csv

import numpy as np
from scipy.linalg import cholesky, solve_triangular

from decision_accuracy import (BUDGET, CUTOFF, FACTOR_VARIANCES, ID, covariance_loss,
                               leading_eigenpairs, long_only_ratio)
from factor_iteration import K, P, REPLICATIONS, SEEDS, STRENGTHS, T, panel, summarise
from portfolio_comparison import save_csv
from portfolio_iteration import PD_TOL, assemble, budget_weights, long_only_weights, simplex_gap
from portfolio_tables import DATA, display, write_body


def simulated_panels(design, strength):
    if design == "band":
        rng = np.random.default_rng(SEEDS["bounded"][STRENGTHS.index(strength)])
        rho = 0.33 / (1 + 0.33**2)
        residual = ID + rho * (np.eye(P, k=1) + np.eye(P, k=-1))
        for _ in range(REPLICATIONS):
            observations, loadings = panel(rng, "bounded", strength)
            rng.standard_normal((P, K))  # Consume the initial block used in the iteration experiment.
            yield observations, loadings, residual
    else:
        rng = np.random.default_rng(9414001)
        block = np.array([[1., 0.8 * np.sqrt(2.)], [0.8 * np.sqrt(2.), 2.]])
        residual = np.kron(np.eye(P // 2), block)
        root = cholesky(block, lower=True)
        for _ in range(REPLICATIONS):
            loadings = rng.uniform(-np.sqrt(3.), np.sqrt(3.), (P, K))
            factors = rng.standard_normal((T, K)) * np.sqrt(FACTOR_VARIANCES)
            innovations = rng.standard_normal((T, P // 2, 2)) @ root.T
            observations = factors @ loadings.T + innovations.reshape(T, P)
            observations -= observations.mean(axis=0)
            yield observations, loadings, residual


def opt_weights(covariance):
    lower = cholesky(covariance, lower=True, check_finite=False)
    weights = budget_weights(lower, BUDGET)
    if weights.min() < 0:
        weights = long_only_weights(lower.T)
    assert abs(simplex_gap(covariance, weights)) < 1e-6
    return weights


def outcomes(design, strength):
    results = []
    for rep, (x, loadings, residual) in enumerate(simulated_panels(design, strength), start=1):
        common = (loadings * FACTOR_VARIANCES) @ loadings.T
        truth = common + residual
        w_opt = opt_weights(truth)
        optimum = w_opt @ truth @ w_opt
        w_population_diagonal = opt_weights(common + np.diag(np.diag(residual)))
        # Both portfolios solve the population problem on the fully invested long-only simplex.
        reallocated_fraction = 0.5 * np.sum(np.abs(w_population_diagonal - w_opt))
        whitener = solve_triangular(cholesky(truth, lower=True), ID, lower=True)
        sample = x.T @ x / (T - 1)
        values, vectors = leading_eigenpairs(sample)
        common_sample = (vectors * values) @ vectors.T
        diagonal = common_sample + np.diag(np.diag(sample - common_sample))
        row = dict(design=design, strength=strength, rep=rep,
                   oracle_holdings=np.count_nonzero(w_opt > 1e-12),
                   population_diagonal=w_population_diagonal @ (truth @ w_population_diagonal) / optimum,
                   population_reallocated_fraction=reallocated_fraction,
                   diagonal=long_only_ratio(diagonal, truth, optimum),
                   diagonal_holdings=np.count_nonzero(opt_weights(diagonal) > 1e-12),
                   equal_weight=truth.mean() / optimum)
        for constant, tag in ((1., "unit"), (1.5, "wide")):
            estimate, thresholded, _ = assemble(sample, common_sample, constant * CUTOFF)
            try:
                cholesky(estimate - PD_TOL * ID, lower=True)
                eligible = True
            except np.linalg.LinAlgError:
                eligible = False
            row.update({tag + "_eligible": int(eligible),
                        tag + "_loss": covariance_loss(estimate, truth, whitener),
                        tag + "_risk": long_only_ratio(estimate, truth, optimum) if eligible else None,
                        tag + "_retained": np.count_nonzero(np.triu(thresholded, 1))})
        results.append(row)
    return results


def read_csv(filename):
    with (DATA / filename).open(newline="") as source:
        return list(csv.DictReader(source))


def extend_task_tables(allocations):
    original = read_csv("task_comparison_summary.csv")
    nonlinear = read_csv("nonlinear_panels.csv")
    labels = {"exact": "Exact POET", "diagonal": "Diagonal residual", "sample": "Sample covariance",
              "lw": "Linear shrinkage"}
    columns = ("loss", "risk_ratio", "spread_pct")
    all_rows = []
    for strength in STRENGTHS:
        rows = []
        for record in original:
            if float(record["strength"]) == strength:
                values = [float(record[column]) for column in columns]
                rows.append([labels[record["method"]], display(values[0]), display(values[1]), display(values[2], 2)])
        cell = [r for r in nonlinear if float(r["strength"]) == strength]
        assert len(cell) == REPLICATIONS
        loss, risk, spread = [np.median([float(r[col]) for r in cell]) for col in columns]
        rows.append(["Nonlinear shrinkage", display(loss), display(risk), display(spread, 2)])
        equal = [r["equal_weight"] for r in allocations if r["design"] == "band" and r["strength"] == strength]
        assert len(equal) == REPLICATIONS
        rows.append(["Equal weights", "---", display(np.median(equal)), "---"])
        if strength == 1.:
            write_body("task_comparison_extended_main", rows)
        all_rows.extend([[f"{strength:.2f}", *row] for row in rows])
    write_body("task_comparison_extended_all", all_rows)


def main():
    rows = []
    for s in STRENGTHS:
        rows.extend(outcomes("band", s))
    rows.extend(outcomes("pairs", 1.))
    save_csv("allocation_design_panels.csv", rows)
    extend_task_tables(rows)
    comparison = []
    summaries = []
    for design, label in (("band", "Homogeneous band"), ("pairs", "Heterogeneous pairs")):
        cell = [r for r in rows if r["design"] == design and r["strength"] == 1.]
        def med(key):
            return np.median([r[key] for r in cell])
        for tag, constant in (("unit", 1.), ("wide", 1.5)):
            eligible = [r for r in cell if r[tag + "_eligible"]]
            paired = [100 * (r["diagonal"] / r[tag + "_risk"] - 1) for r in eligible]
            risk = np.median([r[tag + "_risk"] for r in eligible]) if eligible else None
            stats = summarise(paired) if eligible else None
            lo, hi = stats["median_ci"] if eligible else (None, None)
            comparison.append([label, f"{constant:.1f}", display(med("population_diagonal")),
                               str(len(eligible)), display(med("diagonal")), display(risk),
                               display(stats["median"], 2) if eligible else "---"])
            summaries.append(dict(design=design, constant=constant, eligible=len(eligible),
                                  population_diagonal=med("population_diagonal"), diagonal=med("diagonal"),
                                  poet_risk=risk, paired_percent=stats["median"] if eligible else None,
                                  lower=lo, upper=hi,
                                  population_reallocated_fraction=med("population_reallocated_fraction")))
    write_body("allocation_design", comparison)
    save_csv("allocation_design_summary.csv", summaries)


if __name__ == "__main__":
    main()
