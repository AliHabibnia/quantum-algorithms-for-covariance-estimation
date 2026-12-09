"""Replay statistics supported by the distributed strategy paths and summaries."""
from argparse import ArgumentParser
import csv
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

PANELS = {"us375": 375, "global500": 500}
BASE = ("equal", "sample", "linear", "nonlinear", "diagonal")
PILOTS = ("poet", "coordinates", "projector", "gram")
MULTIPLIERS = ("0.5", "1", "1.5", "2", "3")
FLOORS = ("0.001", "0.01", "0.05", "0.1")
VOL = "annualized_volatility_pct"
TURN = "mean_monthly_one_way_turnover_pct"
DAYS, MONTHS, REPS = 6538, 312, 3000
ANNUAL = 100 * np.sqrt(252)


def check(condition, label):
    if not condition:
        raise ValueError(label)


def close(x, y, label):
    np.testing.assert_allclose(x, y, atol=1e-10, rtol=0, equal_nan=False, err_msg=label)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def column(rows, field):
    return np.array([float(row[field]) for row in rows])


def grid_checks(rows, panel):
    grid = {row["method"]: row for row in rows}
    names = set(BASE)
    for kind in ("hard", "soft"):
        for m in MULTIPLIERS:
            prefix = f"{kind}_{m}_"
            raw = grid[prefix + "raw"]
            names.add(prefix + "raw")
            n = int(raw["eligible_months"])
            check(0 <= n <= MONTHS and int(raw["fallback_months"]) == MONTHS - n, prefix)
            if n == 0:
                for field in (VOL, TURN):
                    close(float(raw[field]), float(grid["equal"][field]), prefix + field)
            if kind == "hard":
                check(n == 0, prefix + "hard eligibility")
            density = float(raw["median_residual_density"])
            check(0 <= density <= 1, prefix + "density")
            close(density, float(grid[f"soft_{m}_raw"]["median_residual_density"]), prefix)
            for floor in FLOORS:
                for repair in ("blend", "projection"):
                    name = f"{prefix}{repair}_{floor}"
                    names.add(name)
                    row = grid[name]
                    check(row["repair"] == repair and float(row["floor"]) == float(floor), name)
                    check(int(row["eligible_months"]) == MONTHS and int(row["fallback_months"]) == 0, name)
                    check(float(row["smallest_repaired_correlation_eig"]) >= float(floor) - 1e-8, name)
                    check(0 <= int(row["months_changed"]) <= MONTHS, name)
                    check(float(row["median_relative_correlation_change"]) >= 0, name)
                    for field in ("median_raw_min_correlation_eig", "median_residual_density"):
                        close(float(row[field]), float(raw[field]), name + field)
                blend = grid[f"{prefix}blend_{floor}"]
                proj = grid[f"{prefix}projection_{floor}"]
                check(0 <= float(blend["median_blend_weight"]) <= 1, prefix)
                check(0 <= float(proj["max_dual_diagonal_error"]) <= 1e-7, prefix)
                check(-1e-9 <= float(proj["max_dual_relative_gap"]) <= 5e-5, prefix)
                change = "median_relative_correlation_change"
                check(float(proj[change]) <= float(blend[change]) + 1e-7, prefix)
    check(len(rows) == len(names) == 95 and grid.keys() == names, panel + " method coverage")
    for name, row in grid.items():
        check(int(row["p"]) == PANELS[panel] and int(row["months"]) == MONTHS
              and int(row["days"]) == DAYS, name)
        if name not in BASE:
            kind, m, repair, *_ = name.split("_")
            check(row["threshold"] == kind and float(row["multiplier"]) == float(m)
                  and row["repair"] == repair, name)
        check(0 < float(row[VOL]) < np.inf and 0 <= float(row[TURN]) <= 100, name)
        if row["max_relative_allocation_gap"]:
            check(0 <= float(row["max_relative_allocation_gap"]) < 3e-6, name)
    return grid


def paths_and_calendar(data, panel, grid):
    daily = read(data / f"{panel}_daily_strategy_returns.csv")
    records = read(data / f"{panel}_rebalance_diagnostics.csv")
    labels = BASE + PILOTS + tuple(m + "_repaired" for m in PILOTS)
    dates = [row["date"] for row in daily]
    check(len(dates) == DAYS and dates == sorted(set(dates)), panel + " dates")
    check((dates[0], dates[-1]) == ("20000104", "20251231"), panel + " span")
    block = np.array([int(row["block"]) for row in daily])
    edges = np.r_[0, np.flatnonzero(np.diff(block)) + 1, len(block)]
    check(np.array_equal(block[edges[:-1]], np.arange(MONTHS)), panel + " blocks")
    check(len(records) == MONTHS * len(labels), panel + " diagnostic count")
    paths = {m: column(daily, m) for m in labels}
    metrics, figure, calendar = {}, {}, []
    link = {m: m for m in BASE}
    link.update(poet="hard_1_raw", poet_repaired="hard_1_blend_0.05")
    for m in labels:
        group = [r for r in records if r["method"] == m]
        check(len(group) == MONTHS and np.isfinite(paths[m]).all(), m)
        for i, r in enumerate(group):
            start, stop = edges[i:i+2]
            train0, train1, trade, first, last = (r[k] for k in
                ("train_start", "train_end", "trade_date", "holding_start", "holding_end"))
            check(train0 < train1 < trade < first <= last and
                  (first, last, int(r["holding_days"])) == (dates[start], dates[stop-1], stop-start), m)
            check(i == 0 or dates[start-1] == trade, m + " rebalance boundary")
            if m == "equal":
                calendar.append((train0, train1, trade))
            check(calendar[i] == (train0, train1, trade), m + " calendar")
        turns = column(group, "one_way_turnover")
        check(np.isnan(turns[0]) and np.all((0 <= turns[1:]) & (turns[1:] <= 1+1e-12)), m)
        eligible = np.array([r["eligible"] == "True" for r in group])
        fallback = column(group, "fallback")
        eig = column(group, "minimum_eigenvalue_scaled")
        if m != "equal":
            check(np.array_equal(eligible, eig > 1e-8), m + " eligibility")
            gaps = column(group, "relative_kkt_gap")[fallback == 0]
            check(np.all((0 <= gaps) & (gaps < 3e-6)), m + " KKT gaps")
        if m in PILOTS:
            check(np.all(fallback == 1) and not eligible.any(), m + " fallback")
            close(paths[m], paths["equal"], m + " equal-weight fallback")
            err = column(group, "relative_frobenius_vs_exact_poet")
            if m == "poet":
                check(np.isnan(err).all(), m + " reference")
            else:
                check(np.all(np.isfinite(err) & (err >= 0)), m + " perturbation")
            figure[m] = {"median_relative_covariance_difference_pct":
                         0.0 if m == "poet" else float(100 * np.median(err))}
        else:
            check(np.all(fallback == 0), m + " unexpected fallback")
        vol = float(ANNUAL * paths[m].std(ddof=1))
        turnover = float(100 * turns[1:].mean())
        metrics[m] = {VOL: vol, TURN: turnover, "fallback_months": int(fallback.sum())}
        if m in link:
            row = grid[link[m]]
            close([vol, turnover, fallback.sum()], [float(row[VOL]), float(row[TURN]),
                  int(row["fallback_months"])], panel + " " + m)
            if m != "equal":
                check(eligible.sum() == int(row["eligible_months"]), m)
            if row["median_min_covariance_eig_scaled"]:
                close(np.median(eig), float(row["median_min_covariance_eig_scaled"]), m)
            if m == "poet_repaired":
                close(np.median(column(group, "correlation_repair_weight")),
                      float(row["median_blend_weight"]), m)
    for m in PILOTS:
        figure[m]["repaired_volatility_difference_bp"] = (
            metrics[m + "_repaired"][VOL] - metrics["poet_repaired"][VOL]) * 100
    result = {"strategy_metrics": metrics, "perturbation_figure": figure,
              "grid_rows_replayed_from_paths": len(link), "daily_records": DAYS,
              "monthly_periods": MONTHS}
    return {key: paths[m] for m, key in link.items()}, edges, result


def pairs_and_bootstrap(rows, grid, paths, edges):
    """Resample holding periods jointly, retaining all days within each period."""
    expected = set()
    for kind in ("hard", "soft"):
        for floor in FLOORS:
            blend = f"{kind}_1_blend_{floor}"
            projection = f"{kind}_1_projection_{floor}"
            for length in (3, 6):
                expected.add((projection, blend, length))
                for method in (projection, blend):
                    for ref in ("linear", "sample", "diagonal"):
                        expected.add((method, ref, length))
    keys = [(r["compared"], r["reference"], int(r["block_months"])) for r in rows]
    check(len(keys) == len(expected) and set(keys) == expected, "contrast coverage")
    for row, (a, b, _) in zip(rows, keys):
        check(int(row["bootstrap_reps"]) == REPS and
              -np.inf < float(row["low_pp"]) <= float(row["high_pp"]) < np.inf, a)
        close(float(row["difference_pp"]), float(grid[a][VOL]) - float(grid[b][VOL]), a + " vs " + b)
    names = list(paths)
    daily = np.column_stack(list(paths.values()))
    counts = np.diff(edges)
    sums = np.add.reduceat(daily, edges[:-1], axis=0)
    squares = np.add.reduceat(daily**2, edges[:-1], axis=0)
    bounds = []
    for length in (3, 6):
        rng = np.random.default_rng(20261208)
        starts = rng.integers(0, MONTHS, size=(REPS, MONTHS // length))
        draws = ((starts[..., None] + np.arange(length)) % MONTHS).reshape(REPS, MONTHS)
        weights = np.stack([np.bincount(d, minlength=MONTHS) for d in draws])
        n = (weights @ counts)[:, None]
        vol = ANNUAL * np.sqrt((weights @ squares - (weights @ sums)**2/n) / (n-1))
        for row, (a, b, k) in zip(rows, keys):
            if length != k or a not in names or b not in names:
                continue
            low, high = np.quantile(vol[:, names.index(a)] - vol[:, names.index(b)], [.025, .975])
            close([low, high], [float(row["low_pp"]), float(row["high_pp"])], a + " vs " + b)
            bounds.append({"compared": a, "reference": b, "block_months": k,
                           "low_pp": float(low), "high_pp": float(high)})
    check(len(bounds) == 6, "replayable interval count")
    return bounds


def nested_checks(data, empirical):
    rows = read(data / "nested_results_by_panel.csv")
    summaries = read(empirical / "prior_nested_dimension_summary.csv")
    controls = read(data / "control_results_by_panel.csv")
    check(len(controls) == 78 and controls == read(empirical / "prior_single_family_controls.csv"),
          "single-family control summaries")
    key = lambda r: (r["p"], r["period"], r["method"])
    groups = {}
    for row in rows:
        groups.setdefault(key(row), []).append(row)
    check(len(rows) == 975 and len(groups) == len(summaries) == 117, "nested coverage")
    for summary in summaries:
        group = groups.pop(key(summary))
        check(len(group) == len({r["case"] for r in group}) == int(summary["panels"]), "nested cases")
        check(all(r["months"] == summary["months_per_panel"] for r in group), "nested periods")
        for col, value in summary.items():
            field, _, stat = col.rpartition("_")
            if stat not in ("median", "minimum", "maximum"):
                continue
            values = [float(r[field]) for r in group if r[field]]
            if values:
                result = {"median": np.median, "minimum": min, "maximum": max}[stat](values)
                close(result, float(value), str(key(summary)) + " " + col)
            else:
                check(value == "", col)
    return len(summaries)


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output", type=Path, help="Optional JSON file for the recomputed statistics")
    parser.add_argument("--vintage", type=Path, help="Optional directory with all 14 original ZIP files")
    args = parser.parse_args()
    empirical = args.root / "empirical"
    data = args.root / "scripts" / "figures" / "data"
    grid = read(empirical / "grid_metrics.csv")
    paired = read(empirical / "paired_intervals.csv")
    check(len(grid) == 190 and len(paired) == 224, "grid and interval sizes")
    for filename in ("grid_metrics.csv", "paired_intervals.csv"):
        if (data / filename).is_file():
            check(read(data / filename) == read(empirical / filename), filename + " copies")
    manifest = json.loads((empirical / "vintage_manifest.json").read_text())
    check(len(manifest) == len({v["file"] for v in manifest}) == 14, "vintage count")
    for v in manifest:
        check(re.fullmatch(r"[0-9a-f]{64}", v["sha256"]) and
              Path(v["file"]).name == v["file"] and v["url"].endswith(v["file"]), "vintage record")
        if args.vintage:
            check(sha256((args.vintage / v["file"]).read_bytes()).hexdigest() == v["sha256"], v["file"])
    result = {"grid_rows_checked": len(grid), "paired_point_estimates_checked": len(paired),
              "vintage_hashes_checked": len(manifest) if args.vintage else 0,
              "nested_summary_rows_recomputed": nested_checks(data, empirical)}
    for panel in PANELS:
        by_method = grid_checks([r for r in grid if r["panel"] == panel], panel)
        paths, edges, report = paths_and_calendar(data, panel, by_method)
        report["replayed_intervals"] = pairs_and_bootstrap(
            [r for r in paired if r["panel"] == panel], by_method, paths, edges)
        result[panel] = report
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
        print("Historical checks passed. Report written to", args.output)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
