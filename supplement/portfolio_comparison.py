"""Evaluate Ledoit--Wolf shrinkage and match every risk column to the same panels."""

import csv

import numpy as np
from scipy.linalg import cholesky, solve_triangular

from factor_iteration import P, T, K, REPLICATIONS, SEEDS, STRENGTHS, panel, summarise
from portfolio_iteration import PD_TOL, budget_weights, long_only_weights, simplex_gap
from portfolio_tables import DATA, display, write_body


def ledoit_wolf_intensity(x, sample):
    """Estimate the shrinkage intensity for a centered panel and scaled-identity target."""
    n, p = x.shape
    empirical = sample * ((n - 1) / n)
    target = np.trace(empirical) / p
    centered_covariance = empirical - target * np.eye(p)
    delta = np.sum(centered_covariance**2)
    if delta == 0:
        return 0.0
    row_norm_squared = np.sum(x**2, axis=1)
    beta = (np.mean(row_norm_squared**2) - np.sum(empirical**2)) / n
    return float(np.clip(beta / delta, 0, 1))


def read_reference(strength):
    with (DATA / f"portfolio_panels_{strength:g}.csv").open(newline="") as stream:
        return {
            (int(row["rep"]), row["iterate"]): row
            for row in csv.DictReader(stream)
            if float(row["threshold_constant"]) == 1.0
        }


def evaluate_strength(strength):
    reference = read_reference(strength)
    rng = np.random.default_rng(SEEDS["bounded"][STRENGTHS.index(strength)])
    identity = np.eye(P)
    budget = np.ones(P)
    correlation = .33 / (1 + .33**2)
    residual = identity + correlation * (np.eye(P, k=1) + np.eye(P, k=-1))
    rows = []
    for rep in range(1, REPLICATIONS + 1):
        x, loadings = panel(rng, "bounded", strength)
        rng.standard_normal((P, K))  # Consume the same starting block as the portfolio run.
        sample = x.T @ x / (T - 1)
        population = (loadings * np.array([1., .6, .3])) @ loadings.T + residual
        sample_row, exact, three, six = [reference[rep, method] for method in ("sample", "exact", "3", "6")]
        np.testing.assert_allclose(np.abs(sample - population).max(), float(sample_row["max_entry"]), rtol=2e-11)

        intensity = ledoit_wolf_intensity(x, sample)
        estimate = (1 - intensity) * sample + intensity * np.trace(sample) / P * identity
        cholesky(estimate - PD_TOL * identity, lower=True, check_finite=False)
        lower = cholesky(estimate, lower=True, check_finite=False)
        weights = budget_weights(lower, budget)
        if weights.min() < 0:
            weights = long_only_weights(lower.T)
        gap = simplex_gap(estimate, weights)
        assert np.isfinite(gap) and abs(gap) < 1e-6
        whitener = solve_triangular(cholesky(population, lower=True, check_finite=False),
                                   identity, lower=True, check_finite=False)
        lw_loss = np.linalg.norm(whitener @ (estimate - population) @ whitener.T, "fro") / np.sqrt(P)
        lw_risk = weights @ (population @ weights) / float(sample_row["long_only_oracle"])
        assert np.isfinite(lw_risk) and lw_risk >= 1 - 1e-9

        row = dict(strength=strength, rep=rep, lw_intensity=intensity, lw_simplex_gap=gap)
        for step, result in ((3, three), (6, six)):
            row[f"pd_{step}"] = int(result["positive_definite"])
            row[f"entry_target_{step}"] = int(float(result["entry_in_b"]) <= 1)
        for name, result in (("three", three), ("exact", exact), ("sample", sample_row)):
            row[f"loss_{name}"] = float(result["relative_frobenius"])
            row[f"risk_{name}"] = float(result["long_only_variance_ratio"])
        row.update(loss_lw=float(lw_loss), risk_lw=float(lw_risk))
        rows.append(row)
    return rows


def summarize_strength(rows):
    matched = [row for row in rows if row["pd_3"]]
    eligible_risk = [row[f"risk_{method}"] for row in matched
                     for method in ("three", "exact", "sample", "lw")]
    assert matched and np.all(np.isfinite(eligible_risk))
    paired = [100 * (row["risk_three"] / row["risk_exact"] - 1) for row in matched]
    paired_summary = summarise(paired)
    lo, hi = paired_summary["median_ci"]
    result = dict(strength=rows[0]["strength"], panels=len(rows), pd_3=len(matched),
                  entry_target_3=sum(row["entry_target_3"] for row in rows),
                  pd_6=sum(row["pd_6"] for row in rows),
                  entry_target_6=sum(row["entry_target_6"] for row in rows),
                  paired_risk_excess_pct=paired_summary["median"],
                  paired_risk_ci_lo_pct=lo, paired_risk_ci_hi_pct=hi,
                  lw_intensity=float(np.median([row["lw_intensity"] for row in rows])))
    for name in ("three", "exact", "sample", "lw"):
        result[f"loss_{name}"] = float(np.median([row[f"loss_{name}"] for row in rows]))
        result[f"matched_risk_{name}"] = float(np.median([row[f"risk_{name}"] for row in matched]))
    return result


def save_csv(filename, rows):
    with (DATA / filename).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    panels, summaries = [], []
    for strength in STRENGTHS:
        rows = evaluate_strength(strength)
        panels.extend(rows)
        summaries.append(summarize_strength(rows))
    save_csv("portfolio_comparison_panels.csv", panels)
    save_csv("portfolio_comparison_summary.csv", summaries)
    methods = ("three", "exact", "sample", "lw")
    table = [[f'{row["strength"]:.2f}',
              *(display(row[f"loss_{method}"]) for method in methods),
              f'{row["pd_3"]}/{row["panels"]}',
              f'{row["entry_target_3"]}/{row["panels"]}',
              *(display(row[f"matched_risk_{method}"]) for method in methods)]
             for row in summaries]
    write_body("portfolio_decision", table)
    intervals = [[f'{row["strength"]:.2f}', str(row["pd_3"]),
                  display(row["paired_risk_excess_pct"], 4),
                  f'[{row["paired_risk_ci_lo_pct"]:.4f}, {row["paired_risk_ci_hi_pct"]:.4f}]',
                  display(row["lw_intensity"])] for row in summaries]
    write_body("portfolio_paired_intervals", intervals)


if __name__ == "__main__":
    main()
