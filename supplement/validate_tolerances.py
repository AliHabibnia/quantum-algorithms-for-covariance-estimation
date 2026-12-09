"""Evaluate three fixed precision choices on fresh pervasive-factor panels.

The choices were selected on the original tolerance grid. Neither the panels
nor the perturbation directions below were used to choose the multipliers.
"""
import numpy as np
from scipy.linalg import cholesky, solve_triangular

from decision_accuracy import CUTOFF, FACTOR_VARIANCES, ID, covariance_loss, leading_eigenpairs, stress_cases
from factor_iteration import P, REPLICATIONS, T, panel, summarise
from portfolio_comparison import save_csv
from portfolio_iteration import PD_TOL, assemble

PANEL_SEED = 632701
NOISE_SEED = 632702
SETTINGS = {"coordinates": (0.1,), "projector": (1.0,), "gram": (0.25,)}


def main():
    rng = np.random.default_rng(PANEL_SEED)
    correlation = 0.33 / (1 + 0.33**2)
    residual = ID + correlation * (np.eye(P, k=1) + np.eye(P, k=-1))
    results = []
    for rep in range(1, REPLICATIONS + 1):
        x, loadings = panel(rng, "bounded", 1.0)
        population = (loadings * FACTOR_VARIANCES) @ loadings.T + residual
        lower = cholesky(population, lower=True)
        whitener = solve_triangular(lower, ID, lower=True)
        sample = x.T @ x / (T - 1)
        values, basis = leading_eigenpairs(sample)
        exact, _, _ = assemble(sample, (basis * values) @ basis.T, CUTOFF)
        exact_loss = covariance_loss(exact, population, whitener)
        cases = stress_cases(rep, sample, basis, values, settings=SETTINGS, noise_seed=NOISE_SEED)
        for route, multiplier, attained_error, pilot, component in cases:
            estimate, _, _ = assemble(pilot, component, CUTOFF)
            loss = covariance_loss(estimate, population, whitener)
            try:
                cholesky(estimate - PD_TOL * ID, lower=True)
                eligible = True
            except np.linalg.LinAlgError:
                eligible = False
            results.append(dict(rep=rep, route=route, multiplier=multiplier,
                                attained_error=attained_error, exact_loss=exact_loss,
                                loss=loss, excess_pct=100 * (loss / exact_loss - 1),
                                eligible=int(eligible)))
    summaries = []
    for route, (multiplier,) in SETTINGS.items():
        rows = [row for row in results if row["route"] == route]
        assert len(rows) == REPLICATIONS
        stats = summarise([row["excess_pct"] for row in rows])
        eligible = sum(row["eligible"] for row in rows)
        summaries.append(dict(route=route, multiplier=multiplier, panels=len(rows),
                              eligible=eligible, median_excess_pct=stats["median"],
                              lower_pct=stats["median_ci"][0], upper_pct=stats["median_ci"][1],
                              meets_illustrative_criteria=int(eligible == len(rows) and stats["median"] <= 5)))
    save_csv("tolerance_validation_panels.csv", results)
    save_csv("tolerance_validation_summary.csv", summaries)


if __name__ == "__main__":
    main()
