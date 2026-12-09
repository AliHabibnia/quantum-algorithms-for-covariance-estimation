"""Reproduce the fixed-panel accuracy, residual-margin and decision comparisons.

The inputs include the iteration paths and linear-shrinkage estimates for each panel.
Each perturbation uses the same random direction across the tolerances on a panel.
"""
import csv

import numpy as np
from scipy.linalg import cholesky, eigh, solve_triangular

from factor_iteration import BASE_TOL, K, P, REPLICATIONS, SEEDS, STRENGTHS, T, panel, summarise
from portfolio_comparison import read_reference, save_csv
from portfolio_iteration import PD_TOL, assemble, budget_weights, long_only_weights, simplex_gap
from portfolio_tables import DATA, display, write_body


FACTOR_VARIANCES = np.array([1.0, 0.6, 0.3])
ID = np.eye(P)
BUDGET = np.ones(P)
CUTOFF = BASE_TOL + P ** -0.5
NOISE_SEED = 20261129
MULTIPLIERS = (0.10, 0.25, 0.50, 1.00)
METHODS = {"exact": "Exact POET", "diagonal": "Diagonal residual",
           "sample": "Sample covariance", "lw": "Ledoit--Wolf"}
ROUTES = {"coordinates": "Coordinates", "projector": "Projector", "gram": "Gram"}


def leading_eigenpairs(matrix):
    values, basis = eigh(matrix, subset_by_index=(P - K, P - 1), check_finite=False)
    # Anchor each sign so the simulated perturbations are reproducible.
    anchors = np.argmax(np.abs(basis), axis=0)
    basis *= np.sign(basis[anchors, np.arange(K)])
    return values, basis


def covariance_loss(estimate, truth, whitener):
    return np.linalg.norm(whitener @ (estimate - truth) @ whitener.T, "fro") / np.sqrt(P)


def spread_variances(matrix):
    """Variances for half-long, half-short holdings in each neighboring pair."""
    diagonal = np.diag(matrix)
    return 0.25 * (diagonal[:-1] + diagonal[1:] - 2 * matrix.diagonal(1))


def long_only_ratio(estimate, truth, optimal_variance):
    lower = cholesky(estimate, lower=True, check_finite=False)
    weights = budget_weights(lower, BUDGET)
    if np.min(weights) < 0:
        weights = long_only_weights(lower.T)
    assert abs(simplex_gap(estimate, weights)) < 1e-6
    return float(weights @ (truth @ weights) / optimal_variance)


def aligned_qr(basis, direction, distance):
    perturbed, _ = np.linalg.qr(basis + distance * direction)
    alignment = np.sum(perturbed * basis, axis=0)
    return perturbed * np.where(alignment < 0, -1., 1.)


def coordinate_readout(basis, direction, target):
    """Choose a point on a QR retraction path with the requested sup error."""
    low, high = 0., 1.
    if np.max(np.abs(aligned_qr(basis, direction, high) - basis)) <= target:
        raise ValueError("Initial bracket does not contain the coordinate target.")
    for _ in range(40):
        midpoint = (low + high) / 2
        candidate = aligned_qr(basis, direction, midpoint)
        if np.max(np.abs(candidate - basis)) <= target:
            low = midpoint
        else:
            high = midpoint
    candidate = aligned_qr(basis, direction, low)
    realised = float(np.max(np.abs(candidate - basis)))
    assert np.isclose(realised, target, rtol=1e-7, atol=1e-12)
    np.testing.assert_allclose(candidate.T @ candidate, np.eye(K), atol=1e-12)
    return candidate, realised


def stress_cases(rep, sample, basis, values, settings=None, noise_seed=NOISE_SEED):
    """Yield the requested routes and tolerances, sharing directions within a panel."""
    if settings is None:
        settings = dict.fromkeys(ROUTES, MULTIPLIERS)
    random = np.random.default_rng(np.random.SeedSequence([noise_seed, rep]))
    coordinate_noise = random.standard_normal((P, K))
    complementary_noise = random.standard_normal((P, K))
    complement, _ = np.linalg.qr(complementary_noise - basis @ (basis.T @ complementary_noise))
    upper = np.triu(random.standard_normal((P, P)))
    gram_noise = upper + np.triu(upper, 1).T
    gram_noise /= np.abs(gram_noise).max()
    for multiplier in settings.get("coordinates", ()):
        coordinate_target = multiplier * BASE_TOL / np.sqrt(P)
        candidate, attained = coordinate_readout(basis, coordinate_noise, coordinate_target)
        yield "coordinates", multiplier, attained, sample, (candidate * values) @ candidate.T
    for multiplier in settings.get("projector", ()):
        projector_target = multiplier * BASE_TOL / np.sqrt(K * P)
        candidate = np.sqrt(1 - projector_target**2) * basis + projector_target * complement
        attained = float(np.linalg.norm(candidate - basis @ (basis.T @ candidate), ord=2))
        np.testing.assert_allclose(candidate.T @ candidate, np.eye(K), atol=1e-12)
        np.testing.assert_allclose(attained, projector_target, rtol=1e-10)
        compressed = candidate.T @ sample @ candidate
        yield "projector", multiplier, attained, sample, (candidate @ compressed) @ candidate.T
    for multiplier in settings.get("gram", ()):
        noisy_sample = sample + multiplier * BASE_TOL * gram_noise
        noisy_values, candidate = leading_eigenpairs(noisy_sample)
        attained = float(np.max(np.abs(noisy_sample - sample)))
        yield "gram", multiplier, attained, noisy_sample, (candidate * noisy_values) @ candidate.T


def evaluate_rule(reference, rep, exact_risk, truth, optimum):
    """Start at three, stop at the first eligible iterate through six, then use 1/p."""
    for step in range(3, 7):
        record = reference[rep, str(step)]
        if int(record["positive_definite"]):
            ratio = float(record["long_only_variance_ratio"])
            return step, False, ratio, 100 * (ratio / exact_risk - 1)
    equal_weights = BUDGET / P
    ratio = float(equal_weights @ (truth @ equal_weights) / optimum)
    return 6, True, ratio, 100 * (ratio / exact_risk - 1)


def simulate_strength(strength, comparison):
    reference = read_reference(strength)
    rng = np.random.default_rng(SEEDS["bounded"][STRENGTHS.index(strength)])
    correlation = .33 / (1 + .33**2)
    residual = ID + correlation * (np.eye(P, k=1) + np.eye(P, k=-1))
    panels, stresses = [], []
    for rep in range(1, REPLICATIONS + 1):
        x, loadings = panel(rng, "bounded", strength)
        rng.standard_normal((P, K))  # Share the generator stream with the iteration study.
        sample = x.T @ x / (T - 1)
        values, basis = leading_eigenpairs(sample)
        common = (basis * values) @ basis.T
        truth = (loadings * FACTOR_VARIANCES) @ loadings.T + residual
        lower = cholesky(truth, lower=True, check_finite=False)
        whitener = solve_triangular(lower, ID, lower=True, check_finite=False)
        raw_residual = sample - common
        diagonal = np.diag(raw_residual)
        assert diagonal.min() > 0
        exact, _, _ = assemble(sample, common, CUTOFF)
        diagonal_estimate = common + np.diag(diagonal)
        row = comparison[strength, rep]
        intensity = float(row["lw_intensity"])
        lw = (1 - intensity) * sample + intensity * np.trace(sample) / P * ID
        matrices = {"exact": exact, "diagonal": diagonal_estimate, "sample": sample, "lw": lw}
        truth_spreads = spread_variances(truth)
        assert np.all(truth_spreads > 0)
        exact_loss = covariance_loss(exact, truth, whitener)
        exact_risk = float(row["risk_exact"])
        np.testing.assert_allclose(exact_loss, float(row["loss_exact"]), rtol=1e-9)
        optimum = float(reference[rep, "exact"]["long_only_oracle"])
        step, fallback, ratio, excess = evaluate_rule(reference, rep, exact_risk, truth, optimum)
        # The smallest off-diagonal threshold uses the two smallest distinct-index scales.
        scales = np.sort(np.sqrt(diagonal))
        half_threshold = CUTOFF * scales[0] * scales[1] / 2
        max_threshold = CUTOFF * scales[-1] * scales[-2]
        g = np.max(np.abs(raw_residual - residual))
        # Lemma 1 with exact eigenvalues gives 2 d A + d² sum(lambda)
        # where A = sum_j lambda_j ||v_j||_infinity. Solve the quadratic for loss b.
        d = BASE_TOL / np.sqrt(P)
        weighted_max_coordinate = values @ np.max(np.abs(basis), axis=0)
        bound_in_b = (2 * d * weighted_max_coordinate + d**2 * values.sum()) / BASE_TOL
        sufficient_d = BASE_TOL / (weighted_max_coordinate +
                                   np.sqrt(weighted_max_coordinate**2 + BASE_TOL * values.sum()))
        # At q=0 the largest row support of this tridiagonal residual is three.
        # H is only a bound on panels that satisfy the margin inequality.
        record = dict(strength=strength, rep=rep, residual_error=g, half_min_threshold=half_threshold,
                      margin_ratio=g / half_threshold, conditional_h_q0=3 * (max_threshold + g) + g,
                      lemma1_bound_in_b=bound_in_b, lemma1_multiplier_for_b=sufficient_d / d,
                      margin_default=int(g <= half_threshold), margin_1p5=int(g <= 1.5 * half_threshold),
                      pd_at_three=int(row["pd_3"]), rule_updates=step, equal_weight_fallback=int(fallback),
                      rule_ratio=ratio, rule_paired_risk_pct=excess,
                      three_paired_loss_pct=100 * (float(row["loss_three"]) / exact_loss - 1))
        for name, matrix in matrices.items():
            if name == "diagonal":
                loss = covariance_loss(matrix, truth, whitener)
                risk = long_only_ratio(matrix, truth, optimum)
            else:
                loss, risk = float(row[f"loss_{name}"]), float(row[f"risk_{name}"])
            spread = 100 * np.median(np.abs(spread_variances(matrix) / truth_spreads - 1))
            record.update({f"loss_{name}": loss, f"risk_{name}": risk, f"spread_pct_{name}": spread})
        panels.append(record)
        if strength == 1.0:
            for route, multiplier, attained, pilot, component in stress_cases(rep, sample, basis, values):
                estimate, _, _ = assemble(pilot, component, CUTOFF)
                loss = covariance_loss(estimate, truth, whitener)
                try:
                    cholesky(estimate - PD_TOL * ID, lower=True, check_finite=False)
                    eligible = True
                except np.linalg.LinAlgError:
                    eligible = False
                risk = long_only_ratio(estimate, truth, optimum) if eligible else np.nan
                stresses.append(dict(strength=strength, rep=rep, route=route, multiplier=multiplier,
                                     attained_output_error=attained, common_error_in_b=np.max(np.abs(component-common))/BASE_TOL,
                                     loss=loss, paired_loss_pct=100 * (loss / exact_loss - 1), pd=int(eligible),
                                     risk_ratio=risk, paired_risk_pct=100 * (risk / exact_risk - 1)))
    return panels, stresses


def median(rows, name):
    return float(np.median([row[name] for row in rows]))


def export_summaries(panels, stresses):
    all_tasks, all_rule, all_margin = [], [], []
    for strength in STRENGTHS:
        group = [row for row in panels if row["strength"] == strength]
        assert len(group) == REPLICATIONS
        for method in METHODS:
            all_tasks.append(dict(strength=strength, method=method, panels=len(group),
                                  loss=median(group, f"loss_{method}"), risk_ratio=median(group, f"risk_{method}"),
                                  spread_pct=median(group, f"spread_pct_{method}")))
        risk_summary = summarise([row["rule_paired_risk_pct"] for row in group])
        loss_summary = summarise([row["three_paired_loss_pct"] for row in group])
        all_rule.append(dict(strength=strength, panels=len(group), pd_three=sum(r["pd_at_three"] for r in group),
                             fallbacks=sum(r["equal_weight_fallback"] for r in group),
                             mean_updates=np.mean([r["rule_updates"] for r in group]),
                             median_ratio=median(group, "rule_ratio"), paired_risk_pct=risk_summary["median"],
                             risk_ci_lo_pct=risk_summary["median_ci"][0], risk_ci_hi_pct=risk_summary["median_ci"][1],
                             fixed_three_loss_pct=loss_summary["median"], loss_ci_lo_pct=loss_summary["median_ci"][0],
                             loss_ci_hi_pct=loss_summary["median_ci"][1]))
        all_margin.append(dict(strength=strength, panels=len(group), residual_error=median(group, "residual_error"),
                               half_min_threshold=median(group, "half_min_threshold"),
                               margin_ratio=median(group, "margin_ratio"),
                               conditional_h_q0=median(group, "conditional_h_q0"),
                               lemma1_bound_in_b=median(group, "lemma1_bound_in_b"),
                               lemma1_multiplier_for_b=median(group, "lemma1_multiplier_for_b"),
                               passing_default=sum(r["margin_default"] for r in group),
                               passing_1p5=sum(r["margin_1p5"] for r in group)))

    stress_summary = []
    for route in ROUTES:
        for multiplier in MULTIPLIERS:
            group = [r for r in stresses if r["route"] == route and r["multiplier"] == multiplier]
            assert len(group) == REPLICATIONS
            eligible = [r for r in group if r["pd"]]
            stress_summary.append(dict(route=route, multiplier=multiplier, panels=len(group),
                                       attained_output_error=median(group, "attained_output_error"),
                                       common_error_in_b=median(group, "common_error_in_b"),
                                       paired_loss_pct=median(group, "paired_loss_pct"), pd=len(eligible),
                                       paired_risk_pct=median(eligible, "paired_risk_pct") if eligible else None))
    save_csv("task_comparison_summary.csv", all_tasks)
    save_csv("all_panel_rule_summary.csv", all_rule)
    save_csv("threshold_margin_summary.csv", all_margin)
    save_csv("tolerance_stress_summary.csv", stress_summary)
    task_rows = [[f"{r['strength']:.2f}", METHODS[r["method"]], display(r["loss"]), display(r["risk_ratio"]),
                  display(r["spread_pct"], 2)] for r in all_tasks]
    write_body("task_comparison_all", task_rows)
    write_body("task_comparison_main", [r[1:] for r in task_rows if r[0] == "1.00"])
    write_body("all_panel_rule", [[f"{r['strength']:.2f}", str(r["pd_three"]), display(r["median_ratio"]),
                                   display(r["paired_risk_pct"], 3),
                                   f"[{r['risk_ci_lo_pct']:.3f}, {r['risk_ci_hi_pct']:.3f}]",
                                   display(r["mean_updates"], 2)] for r in all_rule])
    write_body("threshold_margin", [[f"{r['strength']:.2f}", display(r["residual_error"]),
                                     display(r["half_min_threshold"]), str(r["passing_default"]),
                                     str(r["passing_1p5"])] for r in all_margin])
    write_body("tolerance_stress", [[ROUTES[r["route"]], f"{r['multiplier']:.2f}",
                                     display(r["common_error_in_b"], 3), f"{r['paired_loss_pct']:z.2f}",
                                     str(r["pd"]), display(r["paired_risk_pct"], 2)] for r in stress_summary])


def main():
    with (DATA / "portfolio_comparison_panels.csv").open(newline="") as source:
        comparison = {(float(r["strength"]), int(r["rep"])): r for r in csv.DictReader(source)}
    panels, stresses = [], []
    for strength in STRENGTHS:
        group, perturbations = simulate_strength(strength, comparison)
        panels.extend(group)
        stresses.extend(perturbations)
    save_csv("decision_accuracy_panels.csv", panels)
    route_index = {route: i for i, route in enumerate(ROUTES)}
    stresses.sort(key=lambda r: (r["rep"], r["multiplier"], route_index[r["route"]]))
    save_csv("tolerance_stress_panels.csv", stresses)
    export_summaries(panels, stresses)


if __name__ == "__main__":
    main()
