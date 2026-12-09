"""Compare residual constructions, thresholded supports and covariance loss.

Run from the package root with python supplement/rotation_residuals.py.
The archived cohort uses the original panel and direction streams. Two
fresh cohorts use the independent seeds given in FRESH_COHORTS. The optional
--gpu flag compares CUDA and CPU products in double precision.
"""
import argparse
import csv
import json
import platform
import sys
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path

import numpy as np
from scipy.linalg import LinAlgError, cholesky, eigvalsh, solve_triangular


@dataclass(frozen=True)
class Cohort:
    name: str
    panels: int
    seed: int
    direction_seed: int
    archive: bool = False


FRESH_COHORTS = (
    Cohort("fresh_30_seed_7", 30, 7, 730072),
    Cohort("fresh_100", 100, 20261209, 20261210),
)
RULES = (("hard", 1.0), ("hard", 1.5), ("soft", 1.0))
RESIDUALS = ("subtractive", "projected", "projected_subtractive_diagonal")


def rotated_basis(basis, direction, epsilon):
    complement, _ = np.linalg.qr(direction - basis @ (basis.T @ direction))
    rotated = np.sqrt(1 - epsilon**2) * basis + epsilon * complement
    attained = np.linalg.norm(rotated - basis @ (basis.T @ rotated), ord=2)
    np.testing.assert_allclose(rotated.T @ rotated, np.eye(basis.shape[1]), atol=1e-12)
    np.testing.assert_allclose(attained, epsilon, rtol=1e-8)
    return rotated, float(attained)


def threshold(raw, cutoff, rule, scale_floor):
    # Use the diagonal of this particular residual, including the restored
    # subtractive diagonal in the controlled hybrid comparison.
    diagonal = np.diag(raw).copy()
    sd = np.sqrt(np.maximum(diagonal, scale_floor))
    cutoffs = cutoff * np.outer(sd, sd)
    if rule == "hard":
        filtered = np.where(np.abs(raw) >= cutoffs, raw, 0.0)
    elif rule == "soft":
        filtered = np.sign(raw) * np.maximum(np.abs(raw) - cutoffs, 0.0)
    else:
        raise ValueError(f"Unknown threshold {rule}")
    np.fill_diagonal(filtered, diagonal)
    np.fill_diagonal(cutoffs, 0.0)
    return filtered, float(cutoffs.max())


def gram_matrices(samples, *, xp, n, parity):
    cpu_grams = [x.T @ x / n for x in samples]
    if xp is np:
        return cpu_grams
    stack = xp.asarray(np.stack(samples))
    gpu_grams = xp.asnumpy(stack.transpose(0, 2, 1) @ stack / n)
    np.testing.assert_allclose(gpu_grams, cpu_grams, atol=1e-11, rtol=2e-12)
    parity["checked_gram_matrices"] += len(samples)
    parity["max_absolute_gram_entry_difference"] = max(
        parity["max_absolute_gram_entry_difference"], float(np.max(np.abs(gpu_grams - cpu_grams))))
    return gpu_grams


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=tuple(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def expected_archive(path):
    with path.open(newline="") as stream:
        return {(int(row["rep"]), row["case"]): row for row in csv.DictReader(stream)
                if float(row["multiplier"]) == 1.0}


def run(args):
    sys.path.insert(0, str(args.source.resolve()))
    from decision_accuracy import CUTOFF, FACTOR_VARIANCES, ID, NOISE_SEED, covariance_loss, leading_eigenpairs
    from factor_iteration import BASE_TOL, K, P, REPLICATIONS, SEEDS, T, panel
    from perturbation_shapes import DIRECTION_SEEDS, POPULATION_RESIDUAL
    from portfolio_iteration import PD_TOL, SCALE_FLOOR, assemble

    xp = np
    if args.gpu:
        import cupy
        xp = cupy
    cohorts = (Cohort("archived_selection", REPLICATIONS, SEEDS["bounded"][0],
                      DIRECTION_SEEDS["selection"][0], archive=True), *FRESH_COHORTS)
    archived = expected_archive(args.source / "rotation_rows.csv")
    assert len(archived) == REPLICATIONS * 2
    rows = []
    parity = {"checked_gram_matrices": 0, "max_absolute_gram_entry_difference": 0.0}
    checks = {"archived_records": 0, "archive_max_eigenvalue_difference": 0.0,
              "archive_max_row_multiple_difference": 0.0,
              "max_projected_identity_error": 0.0,
              "max_projected_error_above_reported_bound": 0.0}
    for cohort in cohorts:
        rng = np.random.default_rng(cohort.seed)
        for start in range(0, cohort.panels, 16):
            indices = range(start + 1, min(start + 16, cohort.panels) + 1)
            draws = []
            for _ in indices:
                draws.append(panel(rng, "bounded", 1.0))
                if cohort.archive:
                    rng.standard_normal((P, K))  # Original starting-block draw keeps the panels matched.
            samples = gram_matrices([x for x, _ in draws], xp=xp, n=T-1, parity=parity)
            for rep, (_, loadings), sample in zip(indices, draws, samples):
                population = (loadings * FACTOR_VARIANCES) @ loadings.T + POPULATION_RESIDUAL
                whitener = solve_triangular(cholesky(population, lower=True), ID, lower=True)
                values, basis = leading_eigenpairs(sample)
                exact = (basis * values) @ basis.T
                rules = RULES[:1] if cohort.archive else RULES
                exact_residual = sample - exact
                reference_loss = {}
                reference_support = {}
                for rule, multiplier in rules:
                    if rule == "hard":
                        baseline, residual, _ = assemble(sample, exact, CUTOFF * multiplier)
                    else:
                        residual, _ = threshold(exact_residual, CUTOFF * multiplier, rule, SCALE_FLOOR)
                        baseline = exact + residual
                    reference_support[(rule, multiplier)] = residual != 0
                    reference_loss[(rule, multiplier)] = float(covariance_loss(baseline, population, whitener))

                chooser = np.random.default_rng(np.random.SeedSequence([cohort.direction_seed, rep]))
                selected = chooser.permutation(P)[:K]
                concentrated = np.zeros((P, K))
                concentrated[selected, np.arange(K)] = 1.0
                directions = {"concentrated": concentrated}
                if cohort.archive:
                    gaussian = np.random.default_rng(np.random.SeedSequence([NOISE_SEED, rep]))
                    gaussian.standard_normal((P, K))  # The source draws coordinate noise before projector noise.
                    directions = {"diffuse": gaussian.standard_normal((P, K)), **directions}
                for shape, direction in directions.items():
                    candidate, attained = rotated_basis(basis, direction, BASE_TOL / np.sqrt(K * P))
                    sample_times_basis = sample @ candidate
                    common = candidate @ (candidate.T @ sample_times_basis) @ candidate.T
                    qs = candidate @ sample_times_basis.T
                    cross_terms = qs + qs.T - 2 * common
                    subtractive = sample - common
                    projected = sample - qs - qs.T + common
                    identity_error = float(np.max(np.abs(subtractive - projected - cross_terms)))
                    checks["max_projected_identity_error"] = max(checks["max_projected_identity_error"], identity_error)
                    assert identity_error <= 5e-13
                    hybrid = projected.copy()
                    np.fill_diagonal(hybrid, np.diag(subtractive))
                    residuals = dict(zip(RESIDUALS, (subtractive, projected, hybrid)))
                    if not cohort.archive:
                        residuals.pop("projected_subtractive_diagonal")
                    row_index = int(selected[-1])  # Ascending eigenvalues make this the leading direction.
                    for method, raw in residuals.items():
                        max_raw_change_over_b = float(np.max(np.abs(raw - exact_residual)) / BASE_TOL)
                        for rule, multiplier in rules:
                            used, largest_cutoff = threshold(raw, CUTOFF * multiplier, rule, SCALE_FLOOR)
                            estimate = common + used
                            if method == "subtractive" and rule == "hard":
                                original_estimate, original_residual, _ = assemble(sample, common, CUTOFF * multiplier)
                                np.testing.assert_allclose(estimate, original_estimate, atol=5e-13)
                                np.testing.assert_allclose(used, original_residual, atol=5e-13)
                            minimum = float(eigvalsh(estimate, subset_by_index=(0, 0), check_finite=False)[0])
                            try:
                                cholesky(estimate - PD_TOL * ID, lower=True, check_finite=False)
                                eligible = 1
                            except LinAlgError:
                                eligible = 0
                            assert eligible == int(minimum > PD_TOL)
                            bound = float(np.max(np.abs(cross_terms))) + largest_cutoff
                            max_change = float(np.max(np.abs(estimate - sample)))
                            if method == "projected":
                                checks["max_projected_error_above_reported_bound"] = max(
                                    checks["max_projected_error_above_reported_bound"], max_change - bound)
                                assert max_change <= bound + 5e-13
                            # Support is a set of unordered off-diagonal pairs.
                            # Additions and deletions each count once, irrespective of sign.
                            changed = (used != 0) != reference_support[(rule, multiplier)]
                            np.fill_diagonal(changed, False)
                            assert np.array_equal(changed, changed.T)
                            changed_pairs = int(np.count_nonzero(np.triu(changed, k=1)))
                            changed_row = int(np.count_nonzero(changed[row_index]))
                            retained = int(np.count_nonzero(np.delete(used[row_index], row_index)))
                            loss = float(covariance_loss(estimate, population, whitener))
                            reference = reference_loss[(rule, multiplier)]
                            if cohort.archive and method == "subtractive":
                                old = archived[(rep, shape)]
                                assert eligible == int(old["eligible"])
                                assert row_index == int(old["leading_row"])
                                assert retained == int(old["retained_off_diagonal"])
                                error = abs(minimum - float(old["minimum_eigenvalue"]))
                                np.testing.assert_allclose(error, 0.0, atol=5e-12)
                                checks["archive_max_eigenvalue_difference"] = max(
                                    checks["archive_max_eigenvalue_difference"], error)
                                current_row = float(np.max(np.abs(np.delete((common - exact)[row_index], row_index))) / BASE_TOL)
                                row_error = abs(current_row - float(old["row_change_in_b"]))
                                np.testing.assert_allclose(row_error, 0.0, atol=5e-11)
                                checks["archive_max_row_multiple_difference"] = max(
                                    checks["archive_max_row_multiple_difference"], row_error)
                                checks["archived_records"] += 1
                            rows.append({
                                "cohort": cohort.name, "rep": rep, "panel_seed": cohort.seed,
                                "direction_seed": (NOISE_SEED if shape == "diffuse" else cohort.direction_seed),
                                "shape": shape, "projector_error": attained, "residual": method,
                                "threshold": rule, "multiplier": multiplier, "eligible": eligible,
                                "minimum_eigenvalue": minimum, "population_whitened_loss": loss,
                                "exact_sample_poet_loss": reference, "excess_loss_pct": 100 * (loss / reference - 1),
                                "leading_row_zero_based": row_index, "leading_row_retained_offdiagonal": retained,
                                "changed_unordered_pairs": changed_pairs,
                                "changed_pairs_in_first_direction_row": changed_row,
                                "maximum_raw_change_over_b": max_raw_change_over_b,
                                "residual_offdiagonal_retained": int(np.count_nonzero(used) - np.count_nonzero(np.diag(used))),
                                "cross_block_max_error": float(np.max(np.abs(cross_terms))),
                                "max_entry_change_from_sample": max_change,
                                "projected_change_bound": bound if method == "projected" else "",
                            })
    assert checks["archived_records"] == REPLICATIONS * 2
    grouped = {}
    for row in rows:
        key = tuple(row[name] for name in ("cohort", "shape", "residual", "threshold", "multiplier"))
        grouped.setdefault(key, []).append(row)
    summary = []
    for key, group in grouped.items():
        cohort, shape, method, rule, multiplier = key
        expected = next(design.panels for design in cohorts if design.name == cohort)
        assert [row["rep"] for row in group] == list(range(1, expected + 1))
        summary.append({
            "cohort": cohort, "shape": shape, "residual": method, "threshold": rule, "multiplier": multiplier,
            "panels": len(group), "eligible": sum(row["eligible"] for row in group),
            "median_changed_unordered_pairs": float(np.median([row["changed_unordered_pairs"] for row in group])),
            "panels_unchanged_support": sum(row["changed_unordered_pairs"] == 0 for row in group),
            "median_changed_pairs_in_first_direction_row": float(np.median([row["changed_pairs_in_first_direction_row"] for row in group])),
            "median_maximum_raw_change_over_b": float(np.median([row["maximum_raw_change_over_b"] for row in group])),
            "median_excess_loss_pct": float(np.median([row["excess_loss_pct"] for row in group])),
            "median_minimum_eigenvalue": float(np.median([row["minimum_eigenvalue"] for row in group])),
            "median_leading_row_retained_offdiagonal": float(np.median([row["leading_row_retained_offdiagonal"] for row in group])),
        })
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out / "rotation_residual_panels.csv", rows)
    write_csv(args.out / "rotation_residual_summary.csv", summary)
    details = {
        "primary_threshold": {"entrywise_correlation_tolerance": CUTOFF, "diagonal_scale_floor": SCALE_FLOOR,
                              "positive_definiteness_cutoff": PD_TOL, "strict": True,
                              "coordinate_storage": "zero based"},
        "design": {"p": P, "T": T, "k": K, "strength": 1.0},
        "cohorts": [cohort.__dict__ for cohort in cohorts],
        "eigenvector_sign_convention": "largest absolute coordinate positive; eigenvalues ascending",
        "backend": "CuPy fp64 Gram; CPU SciPy eigensolvers and Cholesky" if args.gpu else "CPU NumPy/SciPy",
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "scipy": version("scipy")},
        "cpu_gpu_parity": parity, "identities_and_archive": checks,
        "support_reference": "Exact sample POET at the same rule and multiplier, with its own residual scales.",
        "support_difference": "Symmetric difference of unordered off-diagonal pairs with nonzero thresholded residual.",
        "raw_error_reference": "Maximum absolute change across all entries from the exact unthresholded residual, divided by b.",
        "b": float(BASE_TOL),
    }
    if args.gpu:
        runtime = xp.cuda.runtime
        device = runtime.getDeviceProperties(runtime.getDevice())["name"]
        details["versions"].update(cupy=xp.__version__, device=device.decode() if isinstance(device, bytes) else device)
    (args.out / "rotation_residual_verification.json").write_text(json.dumps(details, indent=2) + "\n")
    for row in summary:
        print(f'{row["cohort"]:<16} {row["shape"]:<12} {row["residual"]:<31} '
              f'{row["threshold"]} {row["multiplier"]:.1f} '
              f'{row["eligible"]:>3}/{row["panels"]:<3} excess loss {row["median_excess_loss_pct"]:.6g}%')
    print(f"Verified {len(rows)} panel records, {checks['archived_records']} matched archived simulation records, "
          f"and {parity['checked_gram_matrices']} CPU/GPU covariance comparisons.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parent,
                        help="Directory holding the original supplement scripts and rotation_rows.csv")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent,
                        help="Directory for result CSVs and verification JSON")
    parser.add_argument("--gpu", action="store_true", help="Compute and CPU-check float64 CUDA Gram matrices")
    run(parser.parse_args())
