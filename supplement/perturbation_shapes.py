"""Evaluate sensitivity to the spatial pattern of numerical covariance errors."""
from collections import defaultdict

import numpy as np
from scipy.linalg import cholesky, solve_triangular

from decision_accuracy import (CUTOFF, FACTOR_VARIANCES, ID, NOISE_SEED, coordinate_readout,
                               covariance_loss, leading_eigenpairs, stress_cases)
from factor_iteration import BASE_TOL, K, P, REPLICATIONS, SEEDS, STRENGTHS, T, panel, summarise
from portfolio_comparison import save_csv
from portfolio_iteration import PD_TOL, assemble
from portfolio_tables import write_body
from validate_tolerances import PANEL_SEED

PROJECTOR_TARGET = BASE_TOL / np.sqrt(K * P)
COORDINATE_TARGET = BASE_TOL / np.sqrt(P)
RESIDUAL_CORR = 0.33 / (1 + 0.33**2)
POPULATION_RESIDUAL = ID + RESIDUAL_CORR * (np.eye(P, k=1) + np.eye(P, k=-1))
# Use distinct direction seeds for the selected panels and validation panels.
DIRECTION_SEEDS = {"selection": (9411001, 9412001), "validation": (632703, 632704)}


def projector_case(sample, basis, direction, multiplier):
    complement, _ = np.linalg.qr(direction - basis @ (basis.T @ direction))
    epsilon = multiplier * PROJECTOR_TARGET
    candidate = np.sqrt(1 - epsilon**2) * basis + epsilon * complement
    np.testing.assert_allclose(candidate.T @ candidate, np.eye(K), atol=1e-12)
    actual = np.linalg.norm(candidate - basis @ (basis.T @ candidate), ord=2)
    np.testing.assert_allclose(actual, epsilon, rtol=1e-8)
    error = candidate @ candidate.T - basis @ basis.T
    row_error = np.max(np.linalg.norm(error, axis=1)) / PROJECTOR_TARGET
    common = candidate @ (candidate.T @ sample @ candidate) @ candidate.T
    return common, row_error


def perturbations(cohort, strength, rep, sample, basis, values):
    if cohort == "selection":
        settings = {"coordinates": (0.1, 1.0), "gram": (0.25, 1.0)}
        for route, c, _, pilot, component in stress_cases(rep, sample, basis, values, settings):
            yield route, "Gaussian", c, pilot, component, None
        if strength != 1:
            return
        rng = np.random.default_rng(np.random.SeedSequence([NOISE_SEED, rep]))
        rng.standard_normal((P, K))  # coordinates precede the rotation in stress_cases
        component, row_error = projector_case(sample, basis, rng.standard_normal((P, K)), 1.)
        yield "projector", "Diffuse", 1., sample, component, row_error

    concentrated_seed, sign_seed = DIRECTION_SEEDS[cohort]
    rng = np.random.default_rng(np.random.SeedSequence([concentrated_seed, rep]))
    selected_series = rng.permutation(P)[:K]
    direction = np.zeros((P, K))
    direction[selected_series, np.arange(K)] = 1
    sizes = (0.25, 0.5, 1.) if cohort == "selection" else (0.25,)
    for c in sizes:
        component, row_error = projector_case(sample, basis, direction, c)
        yield "projector", "Concentrated", c, sample, component, row_error

    rng = np.random.default_rng(np.random.SeedSequence([sign_seed, rep]))
    signed_direction = rng.choice([-1., 1.], size=(P, K))
    upper = np.triu(rng.choice([-1., 1.], size=(P, P)))
    gram_noise = upper + np.triu(upper, 1).T
    sizes = (0.025, 0.05, 0.1) if cohort == "selection" else (0.05,)
    for c in sizes:
        candidate, _ = coordinate_readout(basis, signed_direction, c * COORDINATE_TARGET)
        yield "coordinates", "Signs", c, sample, (candidate * values) @ candidate.T, None
    sizes = (0.025, 0.05, 0.1, 0.25) if cohort == "selection" else (0.05,)
    for c in sizes:
        pilot = sample + (c * BASE_TOL) * gram_noise
        noisy_values, noisy_basis = leading_eigenpairs(pilot)
        yield "gram", "Signs", c, pilot, (noisy_basis * noisy_values) @ noisy_basis.T, None


def simulate(cohort, strength, seed):
    rng = np.random.default_rng(seed)
    records = []
    for rep in range(1, REPLICATIONS + 1):
        x, loadings = panel(rng, "bounded", strength)
        if cohort == "selection":
            rng.standard_normal((P, K))  # starting block from the convergence experiment
        population = (loadings * FACTOR_VARIANCES) @ loadings.T + POPULATION_RESIDUAL
        whitener = solve_triangular(cholesky(population, lower=True), ID, lower=True)
        sample = x.T @ x / (T - 1)
        values, basis = leading_eigenpairs(sample)
        common = (basis * values) @ basis.T
        exact, _, _ = assemble(sample, common, CUTOFF)
        exact_loss = covariance_loss(exact, population, whitener)
        for route, shape, c, pilot, component, row_error in perturbations(
                cohort, strength, rep, sample, basis, values):
            estimate, _, _ = assemble(pilot, component, CUTOFF)
            excess_loss = 100 * (covariance_loss(estimate, population, whitener) / exact_loss - 1)
            residual_error = (pilot - sample) - (component - common)
            try:
                cholesky(estimate - PD_TOL * ID, lower=True, check_finite=False)
                eligible = 1
            except np.linalg.LinAlgError:
                eligible = 0
            records.append(dict(cohort=cohort, strength=strength, rep=rep, route=route,
                                shape=shape, multiplier=c, row_error_over_unit=row_error,
                                residual_rms_in_b=np.sqrt(np.mean(residual_error**2)) / BASE_TOL,
                                excess_loss_pct=excess_loss, eligible=eligible))
    return records


def main():
    records = []
    for strength, seed in zip(STRENGTHS, SEEDS["bounded"]):
        records.extend(simulate("selection", strength, seed))
    records.extend(simulate("validation", 1., PANEL_SEED))
    save_csv("perturbation_shape_panels.csv", records)
    groups = defaultdict(list)
    for row in records:
        key = tuple(row[k] for k in ("cohort", "strength", "route", "shape", "multiplier"))
        groups[key].append(row)
    summaries, table = [], []
    for (cohort, s, route, shape, c), rows in groups.items():
        assert len(rows) == REPLICATIONS
        loss = summarise([row["excess_loss_pct"] for row in rows])
        row_error = (np.median([row["row_error_over_unit"] for row in rows])
                     if route == "projector" else None)
        rms = np.median([row["residual_rms_in_b"] for row in rows])
        eligible = sum(row["eligible"] for row in rows)
        lo, hi = loss["median_ci"]
        summaries.append(dict(cohort=cohort, strength=s, route=route, shape=shape,
                              multiplier=c, row_error_over_unit=row_error, residual_rms_in_b=rms,
                              excess_loss_pct=loss["median"], lower_pct=lo, upper_pct=hi,
                              eligible=eligible, panels=len(rows)))
        if cohort == "selection" and s == 1 and (route == "projector" or
                                                  (shape == "Signs" and c in (0.05, 0.1))):
            table.append([route.capitalize(), shape, f"{c:.2f}",
                          f"{row_error:.2f}" if row_error is not None else "---",
                          f"{rms:.3f}", f'{loss["median"]:.2f}', f"[{lo:.2f}, {hi:.2f}]",
                          str(eligible)])
    save_csv("perturbation_shape_summary.csv", summaries)
    write_body("perturbation_shapes", table)


if __name__ == "__main__":
    main()
