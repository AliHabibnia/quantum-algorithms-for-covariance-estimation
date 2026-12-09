"""Re-estimate historical diagnostics and optional portfolio paths from dated ZIPs.

Use --help for the entry points.  See README.md for coverage and limitations.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
from scipy.linalg import cholesky, eigh
from scipy.optimize import minimize, nnls

ROOT = Path(__file__).resolve().parents[1]
PANELS = {"us375": (9, 375), "global500": (14, 500)}
MULTIPLIERS = (0.5, 1, 1.5, 2, 3)
FLOORS = (0.001, 0.01, 0.05, 0.1)
BLEND = "hard_1_blend_0.05"
PROJECT = "hard_1_projection_0.05"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_csv(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def family(directory, item):
    """Read the first value-weighted daily section of the named French file."""
    path = directory / item["file"]
    require(path.is_file(), f"Missing historical ZIP: {path}")
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    require(digest == item["sha256"], f"Vintage mismatch for {path.name}, got {digest}")
    with ZipFile(path) as archive:
        member, = [name for name in archive.namelist() if name.lower().endswith(".csv")]
        lines = archive.read(member).decode("latin-1").splitlines()
    require(lines[0].strip() == item["release_header"], f"Release header: {path.name}")
    first = next(i for i, s in enumerate(lines) if re.match(r"^\s*\d{8}\s*,", s))
    require("value-" in " ".join(lines[:first]).lower(), f"Value weights: {path.name}")
    names = [path.stem + ":" + n.strip() for n in next(csv.reader([lines[first-1]]))[1:]]
    dates, returns = [], []
    for row in csv.reader(lines[first:]):
        if not row or not re.fullmatch(r"\d{8}", row[0].strip()):
            break
        day = int(row[0])
        if 19970101 <= day <= 20251231:
            dates.append(day)
            returns.append([float(x) for x in row[1:]])
    require(dates == sorted(set(dates)) and len(dates) == item["dates_in_period"],
            f"Date count or order: {path.name}")
    require(np.shape(returns) == (len(dates), len(names)) and len(names) == item["series"],
            f"Series count: {path.name}")
    return np.array(dates), np.asarray(returns), names


def panel_data(root, directory, panel):
    count, p = PANELS[panel]
    manifest = json.loads((root/"empirical/vintage_manifest.json").read_text())
    require(len(manifest) == 14, "The expected manifest has 14 ordered entries")
    sources = [family(directory, item) for item in manifest[:count]]
    dates = np.array(sorted(set.intersection(*(set(d) for d, _, _ in sources))))
    names = [n for _, _, columns in sources for n in columns]
    require(len(names) == len(set(names)) == p, "Expected unique series")
    x = np.concatenate([r[np.searchsorted(d, dates)] for d, r, _ in sources], axis=1)/100
    require(np.isfinite(x).all() and (x > -0.9999).all(), "Invalid returns or missing codes")
    return dates, x


def calendar(dates, daily):
    trades = np.flatnonzero(np.r_[False, dates[1:]//100 != dates[:-1]//100] &
                            (dates >= 20000101))
    require(len(trades) == 312 and trades[0] >= 252, "Incomplete trading calendar")
    held = dates[trades[0]+1:]
    require(len(held) == 6538 and held[0] == 20000104 and held[-1] == 20251231,
            "Wrong evaluation period")
    np.testing.assert_array_equal(held, [int(r["date"]) for r in daily])
    # The next trade day's return accrues to the old holdings before the close.
    stops = np.r_[trades[1:] + 1, len(dates)]
    months = np.repeat(np.arange(len(trades)), stops - trades - 1)
    np.testing.assert_array_equal(months, [int(r["block"]) for r in daily])
    return list(zip(trades, stops)), months


def minimum(a):
    return float(eigh(a, eigvals_only=True, subset_by_index=(0, 0), check_finite=False)[0])


def nearest(a, floor):
    """Solve the diagonal dual by L-BFGS, then restore feasibility by congruence."""
    p = len(a)
    eye = np.eye(p)
    shifted = a - floor*eye

    def spectral(y):
        matrix = shifted + np.diag(y)
        eig, v = eigh(matrix, driver="evd", check_finite=False)
        negative = eig < 0
        return matrix, eig[negative], v[:, negative]

    def objective(y):
        _, eig, v = spectral(y)
        return .5*(y @ y - eig @ eig), y - (v*v) @ eig

    result = minimize(objective, np.zeros(p), jac=True, method="L-BFGS-B",
                      options=dict(ftol=1e-15, gtol=1e-10, maxiter=500, maxls=30))
    # Near the minimum, cancellation can stall the objective line search.
    # Refine directly with accelerated unit steps on the 1-Lipschitz gradient.
    y = previous = result.x
    for extra in range(501):
        matrix, eig, v = spectral(y)
        gradient = y - (v*v) @ eig
        error = np.max(np.abs(gradient))
        if error <= 5e-8:
            break
        new = y - gradient
        y = new + extra/(extra+3)*(new-previous)
        previous = new
    else:
        raise ArithmeticError(f"Projection diagonal residual {error:g}: {result.message}")
    positive = matrix - (v*eig) @ v.T
    # The congruence normalises the diagonal without moving below the floor.
    z = np.sqrt((1-floor)/np.diag(positive))
    repaired = positive*np.outer(z, z) + floor*eye
    np.fill_diagonal(repaired, 1.)
    return (repaired + repaired.T)/2, result.nit + extra


def allocation(factor):
    """Minimise variance on the simplex via augmented nonnegative least squares."""
    f = np.vstack((factor, np.ones(factor.shape[1])))
    rhs = np.zeros(len(f))
    rhs[-1] = 1.
    ray = nnls(f, rhs, maxiter=10000)[0]
    w = ray/ray.sum()
    g = factor.T @ (factor @ w)
    v = w @ g
    gap = max(0., 2*(v-g.min())/max(v, 1e-12))
    require(np.isfinite(w).all() and w.min() >= 0 and gap < 3e-6, "Allocation check failed")
    return w, gap


def window(x, mode):
    """Return window-level measurements, allocations and optimality diagnostics."""
    x = x - x.mean(axis=0)
    t, p = x.shape
    x /= np.linalg.norm(x)/np.sqrt(p)
    s = x.T @ x
    vals, vecs = eigh(s, subset_by_index=(p-3, p-1), check_finite=False)
    common = (vecs*vals) @ vecs.T
    residual = s - common
    diag = np.diag(residual)
    sigma = np.sqrt(np.maximum(diag, 1e-12))
    base = (np.sqrt(np.log(p)/t) + p**-0.5)*np.outer(sigma, sigma)
    records, allocations = {}, {}
    if mode != "diagnostics":
        allocations["sample"] = allocation(x)
        allocations["diagonal"] = allocation(cholesky(common + np.diag(diag)))
        allocations["equal"] = np.full(p, 1/p), None
    for kind in ("hard", "soft"):
        for mult in MULTIPLIERS:
            name = f"{kind}_{mult:g}"
            cut = mult*base
            if kind == "hard":
                retained = np.where(np.abs(residual) >= cut, residual, 0.)
            else:
                retained = np.sign(residual)*np.maximum(np.abs(residual)-cut, 0.)
            np.fill_diagonal(retained, diag)
            raw = common + retained
            smallest = minimum(raw)
            sd = np.sqrt(np.diag(raw))
            outer = np.outer(sd, sd)
            a = raw/outer
            np.fill_diagonal(a, 1.)
            low = minimum(a)
            norm = np.linalg.norm(a)
            info = dict(raw_min_correlation_eig=low,
                        residual_density=(np.count_nonzero(retained)-np.count_nonzero(diag))/(p*(p-1)))
            eligible = smallest > 1e-8
            records[name+"_raw"] = dict(info, min_covariance_eig_scaled=smallest,
                                        eligible=int(eligible), fallback=int(not eligible))
            if mode == "grid" or (mode == "reference" and name == "soft_3"):
                allocations[name+"_raw"] = (allocation(cholesky(raw)) if eligible
                                             else allocations["equal"])
            for floor in FLOORS:
                alpha = (floor-low)/(1-low) if low < floor else 0.
                change = alpha*np.sqrt(max(0., 1-p/norm**2))
                blend = f"{name}_blend_{floor:g}"
                blend_low = (1-alpha)*low + alpha
                # The congruence lower bound certifies the scaled covariance check.
                require(blend_low*sd.min()**2 > 1e-8, "Cannot certify blend eligibility")
                records[blend] = dict(info, blend_weight=alpha, relative_correlation_change=change,
                                      repaired_min_correlation_eig=blend_low, eligible=1, fallback=0)
                if mode != "grid" and not (mode == "reference" and blend == BLEND):
                    continue
                b = (1-alpha)*a
                np.fill_diagonal(b, 1.)
                allocations[blend] = allocation(cholesky(b*outer))
                projection = f"{name}_projection_{floor:g}"
                c, steps = nearest(a, floor) if low < floor else (a, 0)
                repaired_low = minimum(c)
                require(repaired_low >= floor-1e-8 and repaired_low*sd.min()**2 > 1e-8,
                        "Projection check failed")
                records[projection] = dict(info, relative_correlation_change=np.linalg.norm(c-a)/norm,
                                           repaired_min_correlation_eig=repaired_low,
                                           independent_iterations=steps, eligible=1, fallback=0)
                allocations[projection] = allocation(cholesky(c*outer))
    return records, allocations


def paired(paths, months, targets):
    """Resample fixed monthly holding blocks, aggregating all enclosed daily returns."""
    labels = list(paths)
    x = np.column_stack(list(paths.values()))
    cuts = np.flatnonzero(np.r_[True, months[1:] != months[:-1]])
    np.testing.assert_array_equal(months[cuts], np.arange(312))
    counts = np.diff(np.r_[cuts, len(x)])
    sums = np.add.reduceat(x, cuts, axis=0)
    squares = np.add.reduceat(x*x, cuts, axis=0)
    observed = x.std(axis=0, ddof=1)*np.sqrt(252)*100
    results = []
    for size in (3, 6):
        rng = np.random.default_rng(20261208)
        starts = rng.integers(0, 312, (3000, 312//size))
        draws = (starts[:, :, None] + np.arange(size)) % 312
        indices = draws.reshape(3000, 312) + 312*np.arange(3000)[:, None]
        repeat = np.bincount(indices.ravel(), minlength=3000*312).reshape(3000, 312)
        n = (repeat @ counts)[:, None]
        total = repeat @ sums
        vols = np.sqrt((repeat @ squares - total**2/n)/(n-1))*np.sqrt(252)*100
        for row in targets:
            a, b = row["compared"], row["reference"]
            if int(row["block_months"]) != size or a not in paths or b not in paths:
                continue
            require(int(row["bootstrap_reps"]) == 3000, "Unexpected bootstrap size")
            i, j = labels.index(a), labels.index(b)
            lo, hi = np.quantile(vols[:, i]-vols[:, j], [0.025, 0.975])
            results.append((row, dict(difference_pp=observed[i]-observed[j], low_pp=lo, high_pp=hi)))
    return results


def compare(checks, method, key, actual, target, tol):
    error = abs(float(actual)-float(target))
    checks.append(dict(method=method, metric=key, computed=actual, archived=target,
                       absolute_error=error, tolerance=tol, passed=bool(error <= tol)))


def diagnostics(rows, targets, checks):
    """Compare aggregates. The original full monthly sensitivity grid is unavailable."""
    for name in sorted(set(row["method"] for row in rows)):
        select = [row for row in rows if row["method"] == name]
        target = targets[name]
        def values(column):
            return np.array([r[column] for r in select])
        require(len(select) == int(target["months"]) == 312, "Missing window")
        metrics = {"eligible_months": values("eligible").sum(),
                   "fallback_months": values("fallback").sum()}
        for k in ("residual_density", "raw_min_correlation_eig", "min_covariance_eig_scaled",
                  "blend_weight", "relative_correlation_change"):
            if k in select[0]:
                metrics["median_"+k] = np.median(values(k))
        if "relative_correlation_change" in select[0]:
            metrics["months_changed"] = np.count_nonzero(values("relative_correlation_change") > 1e-12)
            metrics["smallest_repaired_correlation_eig"] = values("repaired_min_correlation_eig").min()
        for key, result in metrics.items():
            tol = 0 if key.endswith("months") or key == "months_changed" else 2e-9
            if "_projection_" in name and tol:
                tol = 1e-6
            compare(checks, name, key, result, target[key], tol)


def simulate(allocations, returns, previous):
    growth = np.cumprod(1+returns, axis=0)
    daily, diagnostics = {}, {}
    for method, (weights, gap) in allocations.items():
        value = growth @ weights
        daily[method] = value/np.r_[1., value[:-1]]-1
        turnover = np.abs(weights-previous[method]).sum()/2 if method in previous else None
        previous[method] = growth[-1]*weights/value[-1]
        diagnostics[method] = dict(turnover=turnover, relative_gap=gap)
    return daily, diagnostics


def run(root, directory, out, panel, mode):
    dates, x = panel_data(root, directory, panel)
    daily = read_csv(root/f"scripts/figures/data/{panel}_daily_strategy_returns.csv")
    windows, months = calendar(dates, daily)
    targets = {r["method"]: r for r in read_csv(root/"empirical/grid_metrics.csv")
               if r["panel"] == panel}
    intervals = [r for r in read_csv(root/"empirical/paired_intervals.csv") if r["panel"] == panel]
    rows, checks, allocations, segments, previous = [], [], [], [], {}
    for month, (trade, stop) in enumerate(windows):
        info, weights = window(x[trade-252:trade], mode)
        dates_row = dict(month=month, train_end=dates[trade-1], trade_date=dates[trade],
                         held_from=dates[trade+1], held_to=dates[stop-1])
        rows.extend(dict(dates_row, method=m, **r) for m, r in info.items())
        if weights:
            by_method, stats = simulate(weights, x[trade+1:stop], previous)
            segments.append(by_method)
            allocations.extend(dict(dates_row, method=m, **r) for m, r in stats.items())
        if (month+1) % 12 == 0:
            print(f"{panel}: {month+1}/312 rebalances", flush=True)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out/"diagnostics.csv", rows)
    diagnostics(rows, targets, checks)
    if segments:
        write_csv(out/"allocations.csv", allocations)
        paths = {m: np.concatenate([d[m] for d in segments]) for m in segments[0]}
        for m, path in paths.items():
            turnover = [r["turnover"] for r in allocations if r["method"] == m and r["month"] > 0]
            require(len(turnover) == 311, "Wrong turnover count")
            tol = 5e-4 if "_projection_" in m else 1e-6
            compare(checks, m, "annualized_volatility_pct", path.std(ddof=1)*100*np.sqrt(252),
                    targets[m]["annualized_volatility_pct"], tol)
            compare(checks, m, "mean_monthly_one_way_turnover_pct", np.mean(turnover)*100,
                    targets[m]["mean_monthly_one_way_turnover_pct"], tol)
            if m in ("equal", "sample", "diagonal", BLEND):
                source = "poet_repaired" if m == BLEND else m
                error = np.max(np.abs(path - np.array([float(r[source]) for r in daily])))
                compare(checks, m, "max_abs_daily_return_difference", error, 0., 1e-7)
        # Use the supplied comparator path directly. It is identified in the output.
        paths["linear"] = np.array([float(r["linear"]) for r in daily])
        compare(checks, "linear", "archived_path_volatility_pct",
                paths["linear"].std(ddof=1)*100*np.sqrt(252),
                targets["linear"]["annualized_volatility_pct"], 1e-9)
        write_csv(out/"daily.csv", [dict(date=r["date"], month=months[i],
                  **{("archived_linear" if m == "linear" else m): path[i] for m, path in paths.items()})
                  for i, r in enumerate(daily)])
        bootstrap = paired(paths, months, intervals)
        require(len(bootstrap) == (14 if mode == "reference" else 112), "Missing contrasts")
        for target, result in bootstrap:
            label = f"{target['compared']} vs {target['reference']} ({target['block_months']} months)"
            for key, value in result.items():
                compare(checks, label, key, value, target[key], 5e-4 if "projection" in label else 1e-6)
    write_csv(out/"comparisons.csv", checks)
    failed = sum(not r["passed"] for r in checks)
    print(f"{panel}: {failed} of {len(checks)} comparisons outside tolerance. See {out}")
    return failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="Directory of manifest-matched ZIPs")
    parser.add_argument("--out", type=Path, required=True, help="Output parent directory")
    parser.add_argument("--panel", choices=(*PANELS, "both"), default="both")
    parser.add_argument("--mode", choices=("diagnostics", "reference", "grid"), default="diagnostics")
    args = parser.parse_args()
    selected = PANELS if args.panel == "both" else (args.panel,)
    failures = sum(run(ROOT, args.dataset, args.out/args.mode/p, p, args.mode) for p in selected)
    if failures:
        raise SystemExit(f"{failures} comparisons outside tolerance")


if __name__ == "__main__":
    main()
