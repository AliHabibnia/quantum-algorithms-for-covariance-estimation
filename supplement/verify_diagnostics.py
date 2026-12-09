"""Recompute the rotation, refit, calibration and Gram summaries from panel records."""

import csv
import json
from collections import defaultdict
from math import isclose
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent


def read(name):
    with (HERE / (name + ".csv")).open(newline="") as stream:
        return list(csv.DictReader(stream))


def check(actual, expected):
    if not isclose(float(actual), float(expected), abs_tol=1e-10, rel_tol=1e-10):
        raise AssertionError((actual, expected))


def med(rows, column):
    return median(float(row[column]) for row in rows)


def cells(stem, keys, n, total):
    groups = defaultdict(list)
    records = read(stem + "_panels")
    summaries = read(stem + "_summary")
    assert len(records) == n and len(summaries) == total
    for row in records:
        groups[tuple(row[c] for c in keys)].append(row)
    for summary in summaries:
        rows = groups.pop(tuple(summary[c] for c in keys))
        assert sorted(int(row["rep"]) for row in rows) == list(range(1, int(summary["panels"]) + 1))
        check(summary["eligible"], sum(int(row["eligible"]) for row in rows))
        yield summary, rows
    assert not groups


def rotations():
    meta = json.loads((HERE / "rotation_residual_verification.json").read_text())
    pd = meta["primary_threshold"]["positive_definiteness_cutoff"]
    assert meta["identities_and_archive"]["archived_records"] == 200
    expected = {
        "subtractive": (6, 46.5, 0, 32, 32.5, 1.263730241),
        "projected": (100, 0, 73, 0, 2, 0.052520633),
        "projected_subtractive_diagonal": (99, 2, 5, 1, 2.5, 1.146990724),
    }
    fresh = {"fresh_30_seed_7": (5, 26, 30), "fresh_100": (9, 91, 100)}
    rules = (("hard", 1.), ("hard", 1.5), ("soft", 1.))
    keys = ("cohort", "shape", "residual", "threshold", "multiplier")
    for s, rows in cells("rotation_residual", keys, 1380, 18):
        for r in rows:
            check(r["eligible"], float(r["minimum_eigenvalue"]) > pd)
            check(r["excess_loss_pct"], 100 * (float(r["population_whitened_loss"]) /
                                               float(r["exact_sample_poet_loss"]) - 1))
            assert 0 <= int(r["changed_pairs_in_first_direction_row"]) <= int(r["changed_unordered_pairs"])
            if r["residual"] == "projected":
                assert float(r["max_entry_change_from_sample"]) <= float(r["projected_change_bound"]) + 5e-13
        for col in ("excess_loss_pct", "minimum_eigenvalue", "leading_row_retained_offdiagonal",
                    "changed_unordered_pairs", "changed_pairs_in_first_direction_row", "maximum_raw_change_over_b"):
            check(s["median_" + col], med(rows, col))
        check(s["panels_unchanged_support"], sum(int(r["changed_unordered_pairs"]) == 0 for r in rows))
        if s["cohort"] == "archived_selection":
            assert s["threshold"] == "hard" and float(s["multiplier"]) == 1 and len(rows) == 100
            if s["shape"] == "diffuse":
                check(s["eligible"], 100)
            else:
                cols = ("eligible", "median_changed_unordered_pairs", "panels_unchanged_support",
                        "median_changed_pairs_in_first_direction_row", "median_leading_row_retained_offdiagonal",
                        "median_maximum_raw_change_over_b")
                for key, value in zip(cols, expected.pop(s["residual"])):
                    assert abs(float(s[key]) - value) < 1e-8
        else:
            i = rules.index((s["threshold"], float(s["multiplier"])))
            check(s["eligible"], fresh[s["cohort"]][i] if s["residual"] == "subtractive" else len(rows))
    assert not expected


def calibration():
    chosen = {"coordinates": .1, "projector": 1., "gram": .25}
    passed = defaultdict(list)
    for s, rows in cells("calibration_diagnostic", ("sample", "route", "multiplier"), 1500, 15):
        assert len(rows) == 100
        for r in rows:
            check(r["numerical_to_sampling_pct"], 100 * float(r["numerical_error"]) / float(r["sampling_error"]))
            check(r["selected"], float(r["multiplier"]) == chosen[r["route"]])
        ratio = med(rows, "numerical_to_sampling_pct")
        loss = med(rows, "paired_loss_pct")
        check(s["median_numerical_to_sampling_pct"], ratio)
        check(s["median_paired_loss_pct"], loss)
        check(s["within_5_pct"], sum(float(r["numerical_to_sampling_pct"]) <= 5 for r in rows))
        original = loss <= 5 and int(s["eligible"]) == len(rows)
        check(s["meets_original_criteria"], original)
        check(s["meets_joint_criteria"], original and ratio <= 5)
        if s["sample"] == "selection":
            for col in ("meets_original_criteria", "meets_joint_criteria"):
                if int(s[col]):
                    passed[s["route"], col].append(float(s["multiplier"]))
    assert len(passed) == 6
    for (route, _), options in passed.items():
        check(max(options), chosen[route])
    costs = read("standardised_gram_cost_panels")
    summary = json.loads((HERE / "standardised_gram_cost_summary.json").read_text())
    assert len(costs) == 300 and len(summary) == 3
    for strength, data in summary.items():
        rows = [r for r in costs if float(r["strength"]) == float(strength)]
        assert len(rows) == data["panels"] == 100
        for col in ("l_over_p2", "jensen_lower_bound", "max_sample_variance"):
            check(data["median_" + col], med(rows, col))
        assert all(float(r["jensen_lower_bound"]) <= float(r["l_over_p2"]) + 1e-14 <= 1 + 2e-14 for r in rows)


def refits():
    """Regroup every refit and match direct fits with archived experiments."""
    from math import hypot, log, sqrt
    b = sqrt(log(500) / 252)
    panel = {(float(x["strength"]), x["rep"], x["iterate"]): x
             for s in ("1", "0.75", "0.5") for x in read("portfolio_panels_" + s)
             if float(x["threshold_constant"]) == 1.}
    rot = {(x["cohort"], x["shape"], x["rep"]): x for x in read("rotation_residual_panels")
           if x["residual"] == "subtractive" and x["threshold"] == "hard"
           and float(x["multiplier"]) == 1. and x["cohort"] != "fresh_30_seed_7"}
    coord = {x["rep"]: x for x in read("perturbation_shape_panels")
             if x["cohort"] == "selection" and x["route"] == "coordinates"
             and x["shape"] == "Gaussian" and float(x["multiplier"]) == float(x["strength"]) == 1.}
    methods = ("direct", "least_squares")
    expected = {("archived_selection", s, "block", str(m), fit)
                for s in (1., .75, .5) for m in range(4) for fit in methods}
    for group, shape in (("archived_selection", "concentrated"), ("archived_selection", "diffuse"),
                         ("fresh_100", "concentrated")):
        expected.update((group, 1., shape, "", fit) for fit in (*methods, "one_more_update"))
    expected.update(("archived_selection", 1., shape, "", fit)
                    for shape in ("gaussian", "signs") for fit in methods)
    keys = ("cohort", "strength", "shape", "updates", "method")
    for summary, rows in cells("refit", keys, 3700, 37):
        cohort, strength, shape, m, method = (summary[k] for k in keys)
        s = float(strength)
        expected.remove((cohort, s, shape, m, method))
        for short, full in (("changed_pairs","changed_unordered_pairs"), ("entry_in_b","entry_in_b"),
                            ("excess_loss_pct","excess_loss_pct"), ("boundary_ratio","boundary_ratio")):
            check(summary["median_" + short], med(rows, full))
        check(summary["same_support"], sum(int(r["changed_unordered_pairs"]) == 0 for r in rows))
        check(summary["entry_target"], sum(float(r["entry_in_b"]) <= 1. for r in rows))
        for row in rows:
            rep = row["rep"]
            check(row["excess_loss_pct"], 100 * (float(row["loss"]) / float(row["exact_loss"]) - 1))
            if shape != "block":
                check(row["eligible"], float(row["minimum_eigenvalue"]) > 1e-8)
            if cohort == "archived_selection":
                check(row["exact_loss"], panel[s, rep, "exact"]["relative_frobenius"])
            if method == "least_squares":
                v = float(row["sample_max_variance"])
                z = sqrt(float(row["boundary_ratio"])) * float(row["tan_theta"])
                check(row["bound_in_b"], v * z / hypot(1., z) / b)
                assert float(row["entry_in_b"]) * b <= v * float(row["sin_phi"]) + 5e-10
                assert float(row["sin_phi"]) <= z / hypot(1., z) + 5e-10
                if shape != "block":
                    check(row["raw_negative_eigenvalues"], 0)
            elif method == "direct":
                if shape == "block":
                    original = panel[s, rep, m]
                    check(row["entry_in_b"], original["entry_in_b"])
                    check(row["eligible"], original["positive_definite"])
                    check(row["loss"], original["relative_frobenius"])
                elif shape in ("diffuse", "concentrated"):
                    original = rot.pop((cohort, shape, rep))
                    for field in ("eligible", "changed_unordered_pairs", "excess_loss_pct", "minimum_eigenvalue"):
                        check(row[field], original[field])
                    check(row["raw_negative_eigenvalues"], 3)
                elif shape == "gaussian":
                    original = coord.pop(rep)
                    check(row["eligible"], original["eligible"])
                    check(row["excess_loss_pct"], original["excess_loss_pct"])
    assert not expected and not rot and not coord


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled.")
    rotations()
    calibration()
    refits()
    print("Verified 3,700 refit records, 1,380 rotation records, 1,500 calibration records and 300 standardised Gram diagnostics.")
