"""Reproduce the selection and validation diagnostics and correlation-scale costs.

Run with OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 for these small matrices.
The original selection and validation scripts and their CSVs are inputs.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import cholesky, solve_triangular


def read_rows(directory, filename):
    with (directory / filename).open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_rows(directory, filename, rows):
    with (directory / filename).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def summarise_calibration(rows):
    groups = {}
    for row in rows:
        key = (row["sample"], row["route"], row["multiplier"])
        groups.setdefault(key, []).append(row)
    summary = []
    for (sample, route, multiplier), group in groups.items():
        ratios = np.array([row["numerical_to_sampling_pct"] for row in group])
        paired_loss = np.median([row["paired_loss_pct"] for row in group])
        eligible = sum(row["eligible"] for row in group)
        summary.append(dict(
            sample=sample, route=route, multiplier=multiplier, panels=len(group),
            selected=group[0]["selected"], median_numerical_to_sampling_pct=np.median(ratios),
            within_5_pct=np.count_nonzero(ratios <= 5), median_paired_loss_pct=paired_loss,
            eligible=eligible, meets_original_criteria=int(paired_loss <= 5 and eligible == len(group)),
            meets_joint_criteria=int(np.median(ratios) <= 5 and paired_loss <= 5 and eligible == len(group)),
        ))
    return sorted(summary, key=lambda row: (row["sample"], row["route"], row["multiplier"]))


def replay(supplement):
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(supplement))
    from decision_accuracy import CUTOFF, FACTOR_VARIANCES, ID, covariance_loss, leading_eigenpairs, stress_cases
    from factor_iteration import BASE_TOL, K, P, REPLICATIONS, SEEDS, STRENGTHS, T, panel
    from portfolio_iteration import PD_TOL, assemble
    from validate_tolerances import NOISE_SEED, PANEL_SEED, SETTINGS

    sampling_archive = {
        int(row["replication"]): float(row["pilot_common_multiple"])
        for row in read_rows(supplement, "factor_panels.csv")
        if row["design"] == "bounded" and float(row["strength"]) == 1
    }
    selection_archive = {
        (int(row["rep"]), row["route"], float(row["multiplier"])): row
        for row in read_rows(supplement, "tolerance_stress_panels.csv")
        if float(row["strength"]) == 1
    }
    validation_archive = {
        (int(row["rep"]), row["route"], float(row["multiplier"])): row
        for row in read_rows(supplement, "tolerance_validation_panels.csv")
    }

    res_corr = 0.33 / (1 + 0.33**2)
    residual = ID + res_corr * (np.eye(P, k=1) + np.eye(P, k=-1))
    calibration, standardised = [], []
    settings = [("selection", strength, seed) for strength, seed in zip(STRENGTHS, SEEDS["bounded"])]
    settings.append(("validation", 1.0, PANEL_SEED))
    for sample_name, strength, seed in settings:
        rng = np.random.default_rng(seed)
        for rep in range(1, REPLICATIONS + 1):
            x, loadings = panel(rng, "bounded", strength)
            if sample_name == "selection":
                # Preserve the block-start consumption in the original selection stream.
                rng.standard_normal((P, K))
                scales = np.sqrt(np.sum(x**2, axis=0) / (T - 1))
                row_abs_means = np.mean(np.abs(x / scales), axis=1)
                l_over_p2 = np.sum(row_abs_means**2) / (T - 1)
                lower = T / (T - 1) * np.mean(row_abs_means)**2
                assert lower - 1e-14 <= l_over_p2 <= 1 + 1e-14
                standardised.append(dict(strength=strength, rep=rep, l_over_p2=l_over_p2,
                                         jensen_lower_bound=lower, max_sample_variance=np.max(scales**2)))
                if strength != 1.0:
                    continue

            sample = x.T @ x / (T - 1)
            truth = (loadings * FACTOR_VARIANCES) @ loadings.T + residual
            values, basis = leading_eigenpairs(sample)
            population_values, population_basis = leading_eigenpairs(truth)
            common = (basis * values) @ basis.T
            population_common = (population_basis * population_values) @ population_basis.T
            sampling = np.max(np.abs(common - population_common))
            assert sampling > 0
            exact, _, _ = assemble(sample, common, CUTOFF)
            lower = cholesky(truth, lower=True, check_finite=False)
            whitener = solve_triangular(lower, ID, lower=True, check_finite=False)
            exact_loss = covariance_loss(exact, truth, whitener)

            if sample_name == "selection":
                np.testing.assert_allclose(sampling / BASE_TOL, sampling_archive[rep], rtol=1e-10)
                cases = stress_cases(rep, sample, basis, values)
            else:
                cases = stress_cases(rep, sample, basis, values, settings=SETTINGS, noise_seed=NOISE_SEED)

            for route, multiplier, attained, pilot, component in cases:
                numerical = np.max(np.abs(component - common))
                estimate, _, _ = assemble(pilot, component, CUTOFF)
                loss = covariance_loss(estimate, truth, whitener)
                excess_pct = 100 * (loss / exact_loss - 1)
                try:
                    cholesky(estimate - PD_TOL * ID, lower=True, check_finite=False)
                    eligible = 1
                except np.linalg.LinAlgError:
                    eligible = 0
                key = (rep, route, multiplier)
                if sample_name == "selection":
                    archived = selection_archive[key]
                    np.testing.assert_allclose(numerical / BASE_TOL, float(archived["common_error_in_b"]),
                                               rtol=1e-8, atol=1e-11)
                    atol = 2e-10
                    expected = [float(archived[name]) for name in
                                ("attained_output_error", "loss", "paired_loss_pct", "pd")]
                    observed = [attained, loss, excess_pct, eligible]
                else:
                    archived = validation_archive[key]
                    atol = 2e-10
                    expected = [float(archived[name]) for name in
                                ("attained_error", "exact_loss", "loss", "excess_pct", "eligible")]
                    observed = [attained, exact_loss, loss, excess_pct, eligible]
                np.testing.assert_allclose(observed, expected, rtol=1e-8, atol=atol)
                calibration.append(dict(
                    sample=sample_name, rep=rep, route=route, multiplier=multiplier,
                    selected=int(multiplier in SETTINGS[route]), numerical_error=numerical,
                    sampling_error=sampling, numerical_to_sampling_pct=100 * numerical / sampling,
                    paired_loss_pct=excess_pct, eligible=eligible,
                ))

    assert len(calibration) == len(selection_archive) + len(validation_archive)
    assert len(standardised) == REPLICATIONS * len(STRENGTHS)
    summary = summarise_calibration(calibration)
    for route, (chosen,) in SETTINGS.items():
        for criterion in ("meets_original_criteria", "meets_joint_criteria"):
            passing = [row["multiplier"] for row in summary
                       if row["sample"] == "selection" and row["route"] == route and row[criterion]]
            assert max(passing) == chosen
    return calibration, summary, standardised


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--supplement", type=Path, default=Path(__file__).resolve().parent,
                        help="Directory holding the original scripts and archived CSVs.")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    calibration, summary, standardised = replay(args.supplement.resolve())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_rows(args.output_dir, "calibration_diagnostic_panels.csv", calibration)
    write_rows(args.output_dir, "calibration_diagnostic_summary.csv", summary)
    write_rows(args.output_dir, "standardised_gram_cost_panels.csv", standardised)
    gram_summary = {}
    for strength in dict.fromkeys(row["strength"] for row in standardised):
        rows = [row for row in standardised if row["strength"] == strength]
        gram_summary[str(strength)] = {
            "panels": len(rows),
            "median_l_over_p2": np.median([row["l_over_p2"] for row in rows]),
            "median_jensen_lower_bound": np.median([row["jensen_lower_bound"] for row in rows]),
            "median_max_sample_variance": np.median([row["max_sample_variance"] for row in rows]),
        }
    with (args.output_dir / "standardised_gram_cost_summary.json").open("w") as stream:
        json.dump(gram_summary, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
