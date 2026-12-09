"""Check the numerical comparisons and the corresponding publication table bodies.

Run after the replication scripts with one BLAS thread. No files are modified.
"""
import csv
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

import numpy as np
from scipy.linalg import eigh
from scipy.stats import binom

from factor_iteration import BASE_TOL, K, P, REPLICATIONS, SEEDS, STRENGTHS, T, panel


DATA = Path(__file__).resolve().parent
TABLES = DATA.parent / "tables"


def read(name):
    with (DATA / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def table_rows(name):
    with (TABLES / (name + ".tex")).open() as stream:
        return [[cell.strip() for cell in line.strip().removesuffix(r"\\").split("&")]
                for line in stream if line.strip()]


def check_table(name, rows):
    actual = table_rows(name)
    assert len(actual) == len(rows), (name, len(actual), len(rows))
    assert sorted(actual) == sorted(rows), (name, actual, rows)


def groups(records, *columns):
    result = defaultdict(list)
    for row in records:
        result[tuple(row[col] for col in columns)].append(row)
    return result


def number(row, col):
    return float(row[col])


def med(rows, col):
    return median(number(row, col) for row in rows)


def med_interval(values):
    """Central nonrandomised binomial order-statistic interval for the median."""
    values = sorted(values)
    n = len(values)
    rank = int(binom.ppf(0.025, n, 0.5))
    return median(values), values[rank - 1], values[n - rank]


def panel_key(row):
    return number(row, "strength"), int(row["rep"])


def check_panel_ids(rows):
    assert sorted(int(row["rep"]) for row in rows) == list(range(1, REPLICATIONS + 1))


def verify_update_counts():
    """Replay classical first crossings, with relative eigenvalue tolerance held at b."""
    archive = {int(row["replication"]): row for row in read("factor_panels.csv")
               if row["design"] == "bounded" and number(row, "strength") == 1}
    rng = np.random.default_rng(SEEDS["bounded"][0])
    differences = defaultdict(list)
    for rep in range(1, REPLICATIONS + 1):
        observations, _ = panel(rng, "bounded", 1.)
        sample = observations.T @ observations / (T - 1)
        eigvals, reference = eigh(sample, subset_by_index=(P - K, P - 1))
        reference = reference[:, ::-1]
        eigvals = eigvals[::-1]
        basis, _ = np.linalg.qr(rng.standard_normal((P, K)))
        hits = {}
        for update in range(61):
            outside = basis - reference @ (reference.T @ basis)
            projector = np.linalg.norm(outside, 2) * np.sqrt(P * K) / BASE_TOL
            values, rotations = np.linalg.eigh(basis.T @ sample @ basis)
            axes = basis @ rotations[:, ::-1]
            axes *= np.where(np.sum(axes * reference, axis=0) < 0, -1, 1)
            coordinate = abs(axes - reference).max() * np.sqrt(P) / BASE_TOL
            eigenvalue = abs(values[::-1] / eigvals - 1).max() / BASE_TOL
            for multiplier in (1., .25):
                if projector <= multiplier:
                    hits.setdefault(("projector", multiplier), update)
            for multiplier in (1., .1, .05):
                if coordinate <= multiplier and eigenvalue <= 1:
                    hits.setdefault(("coordinate", multiplier), update)
            if len(hits) == 5:
                break
            basis, _ = np.linalg.qr(observations.T @ (observations @ basis) / (T - 1))
        assert hits["projector", 1.] == int(archive[rep]["projector"])
        assert hits["coordinate", 1.] == int(archive[rep]["ritz"])
        for route, old, new in (("projector", 1., .25), ("coordinate", 1., .05),
                                ("coordinate", .1, .05)):
            differences[route, old, new].append(hits[route, new] - hits[route, old])
    expected = {("projector", 1., .25): 23, ("coordinate", 1., .05): 95,
                ("coordinate", .1, .05): 16}
    for case, counts in differences.items():
        assert Counter(counts) == {0: REPLICATIONS - expected[case], 1: expected[case]}


def verify_allocations(decisions, nonlinear):
    allocations = read("allocation_design_panels.csv")
    cells = groups(allocations, "design", "strength")
    assert len(cells) == 4
    for rows in cells.values():
        check_panel_ids(rows)
        for row in rows:
            assert min(number(row, col) for col in ("population_diagonal", "equal_weight", "diagonal")) >= 1-1e-8
            assert 0 <= number(row, "population_reallocated_fraction") <= 1 + 1e-12
            if row["design"] == "band":
                old = decisions[panel_key(row)]
                np.testing.assert_allclose([number(row, "unit_loss"), number(row, "diagonal")],
                                           [number(old, "loss_exact"), number(old, "risk_diagonal")], rtol=1e-8)
    methods = {"Exact POET":"exact", "Diagonal residual":"diagonal",
               "Sample covariance":"sample", "Linear shrinkage":"lw"}
    all_table = []
    for strength in STRENGTHS:
        key = f"{strength:.2f}"
        rows = [row for (s, _),row in decisions.items() if s == strength]
        check_panel_ids(rows)
        for label, method in methods.items():
            all_table.append([key, label, f'{med(rows, "loss_"+method):.3f}',
                              f'{med(rows, "risk_"+method):.3f}', f'{med(rows, "spread_pct_"+method):.2f}'])
        new = [row for row in nonlinear if number(row, "strength") == strength]
        check_panel_ids(new)
        all_table.append([key, "Nonlinear shrinkage", f'{med(new,"loss"):.3f}',
                          f'{med(new,"risk_ratio"):.3f}', f'{med(new,"spread_pct"):.2f}'])
        band = [r for r in allocations if r["design"] == "band" and number(r,"strength") == strength]
        all_table.append([key, "Equal weights", "---", f'{med(band,"equal_weight"):.3f}', "---"])
    check_table("task_comparison_extended_all", all_table)
    check_table("task_comparison_extended_main", [row[1:] for row in all_table if row[0] == "1.00"])
    summary = {(r["design"],number(r,"constant")): r for r in read("allocation_design_summary.csv")}
    body = []
    for design,label in (("band","Homogeneous band"),("pairs","Heterogeneous pairs")):
        rows = [r for r in allocations if r["design"] == design and number(r,"strength") == 1]
        reallocated = med(rows, "population_reallocated_fraction")
        reported_percent = {"band": 1.42, "pairs": 32.29}[design]
        assert round(100 * reallocated, 2) == reported_percent
        for c, tag in ((1.,"unit"),(1.5,"wide")):
            valid = [r for r in rows if int(r[tag+"_eligible"])]
            paired = [100*(number(r,"diagonal")/number(r,tag+"_risk")-1) for r in valid]
            record = summary[design,c]
            np.testing.assert_allclose(number(record, "population_reallocated_fraction"), reallocated)
            assert int(record["eligible"]) == len(paired)
            if paired:
                est, lo, hi = med_interval(paired)
                np.testing.assert_allclose([est,lo,hi],[number(record,k) for k in ("paired_percent","lower","upper")])
                risk, delta = f'{med(valid,tag+"_risk"):.3f}', f'{est:.2f}'
            else:
                assert record["paired_percent"] == record["lower"] == record["upper"] == ""
                risk, delta = "--", "---"
            body.append([label,f"{c:.1f}",f'{med(rows,"population_diagonal"):.3f}',str(len(valid)),
                         f'{med(rows,"diagonal"):.3f}',risk,delta])
    check_table("allocation_design", body)


def verify_shapes():
    cols = ("cohort","strength","route","shape","multiplier")
    cells = groups(read("perturbation_shape_panels.csv"), *cols)
    summary = {tuple(r[c] for c in cols): r for r in read("perturbation_shape_summary.csv")}
    assert cells.keys() == summary.keys()
    body = []
    for key,rows in cells.items():
        check_panel_ids(rows)
        cohort,strength,route,shape,mult = key
        estimate, lo, hi = med_interval(number(row,"excess_loss_pct") for row in rows)
        rms = med(rows,"residual_rms_in_b")
        eligible = sum(int(row["eligible"]) for row in rows)
        record = summary[key]
        assert eligible == int(record["eligible"])
        np.testing.assert_allclose([estimate,lo,hi,rms],
                                   [number(record,c) for c in ("excess_loss_pct","lower_pct","upper_pct","residual_rms_in_b")])
        if route == "projector":
            row_norm = med(rows,"row_error_over_unit")
            np.testing.assert_allclose(row_norm,number(record,"row_error_over_unit"))
        if cohort=="selection" and float(strength)==1 and (route=="projector" or (shape=="Signs" and float(mult) in (.05,.1))):
            body.append([route.capitalize(),shape,f"{float(mult):.2f}",
                         f"{row_norm:.2f}" if route=="projector" else "---",f"{rms:.3f}",
                         f"{estimate:.2f}",f"[{lo:.2f}, {hi:.2f}]",str(eligible)])
    check_table("perturbation_shapes",body)


def verify_residuals(decisions):
    screens = read("residual_screening.csv")
    cert = read("residual_certificates.csv")
    traces = read("product_trace.csv")
    for table, keys, cells in [(screens, ("strength", "multiplier"), 6),
                               (cert, ("strength", "setting"), 9),
                               (traces, ("strength",), 3)]:
        sets = groups(table, *keys)
        assert len(sets) == cells
        for rows in sets.values():
            check_panel_ids(rows)
    for r in screens:
        passing = number(r, "max_row_norm") < number(r, "cutoff") / 2
        assert bool(int(r["max_row_pass"])) == passing
        assert not passing
    for r in cert:
        reference = decisions[panel_key(r)]
        c = number(r, "multiplier")
        expected = number(reference, "residual_error") / number(reference,"half_min_threshold")
        np.testing.assert_allclose(expected, number(r,"panel_minimum"))
        assert bool(int(r["margin_holds"])) == (c >= number(r, "panel_minimum"))
        assert int(r["retained_offdiag_pairs"]) == 0
        np.testing.assert_allclose([number(r,"loss"),number(r,"risk_ratio")],
                                   [number(reference,"loss_diagonal"),number(reference,"risk_diagonal")])
    for r in traces:
        assert int(r["dimension"]) == P * (P + 1) // 2
        expected = np.sqrt(number(r,"trace_sigma_y")) * np.log(number(r,"dimension")/number(r,"failure_probability")) / BASE_TOL
        np.testing.assert_allclose(number(r,"precision_parameter"), expected)
    return len(screens), len(cert), len(traces)


def verify_pairs(decisions, nonlinear_rows):
    nonlinear = {panel_key(r): number(r, "risk_ratio") for r in nonlinear_rows}
    metrics = defaultdict(list)
    for key,r in decisions.items():
        if key[0] != 1:
            continue
        exact = number(r,"risk_exact")
        diag = number(r,"risk_diagonal")
        metrics["risk reduction diagonal vs exact, percent"].append(100*(1-diag/exact))
        metrics["excess over oracle reduction diagonal vs exact, percent"].append(100*(1-(diag-1)/(exact-1)))
        metrics["spread error sample minus exact, percentage points"].append(number(r,"spread_pct_sample")-number(r,"spread_pct_exact"))
        metrics["spread error sample minus linear shrinkage, percentage points"].append(number(r,"spread_pct_sample")-number(r,"spread_pct_lw"))
        metrics["risk increase nonlinear vs diagonal, percent"].append(100*(nonlinear[key]/diag-1))
    recorded = read("paired_comparisons.csv")
    assert {r["paired_estimand"] for r in recorded} == metrics.keys() and len(recorded) == len(metrics)
    for r in recorded:
        observed = metrics[r["paired_estimand"]]
        assert len(observed) == int(r["panels"]) == REPLICATIONS
        np.testing.assert_allclose(med_interval(observed), [number(r,k) for k in ("median","lower_rank40","upper_rank61")])
        assert int(r["positive"]) == sum(x>0 for x in observed)
        assert int(r["negative"]) == sum(x<0 for x in observed)


def verify_legacy(decisions):
    """Check all-panel vs eligible cohorts and reported validation loss independently."""
    comparison = read("portfolio_comparison_panels.csv")
    by_strength = groups(comparison, "strength")
    conditional = []
    unconditional = []
    for s in STRENGTHS:
        records = by_strength[str(s),]
        check_panel_ids(records)
        for r in records:
            np.testing.assert_allclose(number(r,"risk_sample"), number(decisions[panel_key(r)],"risk_sample"))
        conditional.append(f'{med([r for r in records if int(r["pd_3"])],"risk_sample"):.3f}')
        unconditional.append(f'{med(records,"risk_sample"):.3f}')
    table = sorted(table_rows("portfolio_decision"), reverse=True)
    assert conditional == [row[-2] for row in table]
    sample = next(r for r in table_rows("portfolio_risks") if r[0]==r"$S$")
    assert unconditional == sample[3::3]

    validation = read("tolerance_validation_panels.csv")
    summaries = groups(read("tolerance_validation_summary.csv"), "route")
    for (route,), rows in groups(validation, "route").items():
        check_panel_ids(rows)
        increases = [100*(number(r,"loss")/number(r,"exact_loss")-1) for r in rows]
        summary, = summaries[route,]
        np.testing.assert_allclose(med_interval(increases), [number(summary,k) for k in ("median_excess_pct","lower_pct","upper_pct")])
        assert sum(int(r["eligible"]) for r in rows) == int(summary["eligible"])


def verify_query_counts():
    """Check finite amplitude-estimation examples against the full theorem inequality."""
    import json
    data = json.loads((DATA / "checks.json").read_text())
    r = np.sqrt(2/(T-1))
    for overlap, expected in ((.3,data["fixed_portfolio"]["amplitude_parameter"]),
                              (1/P,data["fixed_portfolio"]["small_overlap_per_run"]),
                              (.1,data["additional_bounds"]["minus_example_calls"])):
        # Solve the positive quadratic in N for the specified additive tolerance r*a.
        leading = 2*np.pi*np.sqrt(overlap*(1-overlap))
        parameter = (leading + np.sqrt(leading**2 + 4*r*overlap*np.pi**2)) / (2*r*overlap)
        assert int(np.ceil(parameter)) == expected
    assert data["fixed_portfolio"]["evaluations"] == 7*data["fixed_portfolio"]["amplitude_parameter"]
    np.testing.assert_allclose(BASE_TOL,data["tolerances_p500_T252"]["b"])


def main():
    decisions = {panel_key(row): row for row in read("decision_accuracy_panels.csv")}
    assert len(decisions) == len(STRENGTHS) * REPLICATIONS
    nonlinear = read("nonlinear_panels.csv")
    verify_allocations(decisions, nonlinear)
    verify_pairs(decisions, nonlinear)
    nscreen,ncert,ntrace = verify_residuals(decisions)
    verify_shapes()
    verify_legacy(decisions)
    verify_update_counts()
    verify_query_counts()
    print(f"Verified extended portfolio tables, paired intervals, {nscreen} row screens, "
          f"{ncert} threshold certificates, {ntrace} product traces, perturbation tables, "
          "classical update counts and query examples.")


if __name__ == "__main__":
    main()
