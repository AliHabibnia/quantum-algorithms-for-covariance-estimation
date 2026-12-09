"""Reproduce the factor-panel illustration, its figure and the appendix table.

Run with single-threaded BLAS for these small matrices, for example
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python3 supplement/factor_iteration.py
"""
import argparse
import csv
import json
import math
import platform
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
P, T, K = 500, 252, 3
REPLICATIONS = 100
STRENGTHS = (1.0, 0.75, 0.5)
# Each condition has its own generator. Re-running one condition gives the same panels.
SEEDS = {"bounded": (20261130, 20261131, 20261132), "gaussian": (20261201, 20261202, 20261203)}
TARGETS = ("common", "ritz", "projector")
BASE_TOL = np.sqrt(np.log(P) / T)


def panel(rng, design, strength):
    if design == "bounded":
        loadings = rng.uniform(-np.sqrt(3), np.sqrt(3), (P, K))
    else:
        loadings = rng.standard_normal((P, K))
    loadings *= P ** ((strength - 1) / 2)
    factors = rng.standard_normal((T, K)) * np.sqrt([1.0, 0.6, 0.3])
    shocks = rng.standard_normal((T, P + 1))
    residuals = (shocks[:, :-1] + 0.33 * shocks[:, 1:]) / np.sqrt(1 + 0.33**2)
    x = factors @ loadings.T + residuals
    return x - x.mean(axis=0), loadings


def first_crossings(x, loadings, rng):
    sample = x.T @ x / (T - 1)
    values, vectors = np.linalg.eigh(sample)
    eigenvalues = values[-K:][::-1]
    reference = vectors[:, -K:][:, ::-1]
    common = (reference * eigenvalues) @ reference.T
    basis, _ = np.linalg.qr(rng.standard_normal((P, K)))
    overlap = reference.T @ basis
    tangent = np.linalg.norm(np.linalg.solve(overlap.T, (basis - reference @ overlap).T).T, 2)
    ratio = values[-K - 1] / eigenvalues[-1]
    tol = BASE_TOL / np.sqrt(P * K)
    answer = {"gap_ratio": ratio, "start_tangent": tangent,
              "bound_updates": max(0, math.ceil(np.log(tangent / tol) / np.log(1 / ratio)))}
    # Population quantities conditional on the loading draw. The standardised
    # loss uses true marginal scales, with no estimated scale in its denominator.
    residual_cov = np.eye(P)
    adjacent = np.arange(P - 1)
    residual_cov[adjacent, adjacent + 1] = residual_cov[adjacent + 1, adjacent] = .33 / (1 + .33**2)
    population = (loadings * np.array([1., .6, .3])) @ loadings.T + residual_cov
    pop_values, pop_vectors = np.linalg.eigh(population)
    pop_axes = pop_vectors[:, -K:][:, ::-1]
    pop_axes *= np.where(np.sum(pop_axes * reference, axis=0) < 0, -1, 1)
    pop_common = (pop_axes * pop_values[-K:][::-1]) @ pop_axes.T
    pop_sd = np.sqrt(np.diag(population))
    cov_error = np.abs(sample - population)
    answer["pilot_cov_raw_multiple"] = np.max(cov_error) / BASE_TOL
    answer["pilot_cov_standardised_multiple"] = np.max(cov_error / np.outer(pop_sd, pop_sd)) / BASE_TOL
    answer["pilot_common_multiple"] = np.max(np.abs(common - pop_common)) / BASE_TOL
    answer["pilot_coordinate_multiple"] = np.max(np.abs(reference - pop_axes)) * np.sqrt(P) / BASE_TOL
    hit = {}
    for update in range(61):
        outside = basis - reference @ (reference.T @ basis)
        projector_error = np.linalg.norm(outside, 2)
        compressed = basis.T @ sample @ basis
        estimated_common = basis @ compressed @ basis.T
        entry_error = np.max(np.abs(estimated_common - common))
        ritz_values, axes = np.linalg.eigh(compressed)
        ritz_basis = basis @ axes[:, ::-1]
        ritz_basis *= np.where(np.sum(ritz_basis * reference, axis=0) < 0, -1, 1)
        eigenvalue_error = np.max(np.abs(ritz_values[::-1] / eigenvalues - 1))
        coordinate_error = np.max(np.abs(ritz_basis - reference))
        errors = {"projector": projector_error / tol, "common": entry_error / BASE_TOL,
                  "ritz": max(eigenvalue_error / BASE_TOL, coordinate_error * np.sqrt(P) / BASE_TOL)}
        for name, error in errors.items():
            if error <= 1 and name not in hit:
                hit[name] = update
        if len(hit) == len(TARGETS):
            answer.update(hit)
            assert answer["projector"] <= answer["bound_updates"] + 1e-8
            return answer
        basis, _ = np.linalg.qr(x.T @ (x @ basis) / (T - 1))
    raise RuntimeError("A diagnostic did not cross its target by 60 updates.")


def summarise(values):
    a = np.sort(values)
    # Conservative >=95% distribution-free interval for the population median.
    # Endpoints are sample order statistics. With ties coverage can be larger.
    n = len(a)
    cumulative = np.cumsum([math.comb(n, i) / 2**n for i in range(n + 1)])
    j = max(j for j in range(1, n // 2 + 1) if 2 * cumulative[j - 1] <= 0.05)
    return {"median": float(np.median(a)), "p05": float(np.quantile(a, .05)),
            "p95": float(np.quantile(a, .95)), "median_ci": [float(a[j - 1]), float(a[n - j])]}


def make_figure(summary, destination=ROOT / "figures" / "factor_iteration.pdf"):
    colors = ["#00766e", "#ac4b14", "#354f85"]
    markers = ["o", "s", "D"]
    labels = ["Common-component entries", "Signed eigenpairs", "Leading projector"]
    figure, ax = plt.subplots(figsize=(8.0, 3.25), layout="constrained")
    for index, (name, label) in enumerate(zip(TARGETS, labels)):
        y = np.arange(3)[::-1] + (1 - index) * .16
        records = [summary["bounded"][str(s)][name] for s in STRENGTHS]
        med = np.array([r["median"] for r in records])
        low = med - np.array([r["p05"] for r in records])
        high = np.array([r["p95"] for r in records]) - med
        ax.errorbar(med, y, xerr=[low, high], fmt=markers[index], color=colors[index],
                    markeredgecolor="white", markeredgewidth=.6, markersize=7,
                    capsize=3, lw=1.7, label=label)
    ax.set_yticks([2, 1, 0], ["1.00  (pervasive)", "0.75", "0.50"])
    ax.set_ylabel("Factor strength  s")
    ax.set_xlabel("Updates to reach the target")
    ax.set_ylim(-.43, 2.48)
    ax.set_xlim(left=0)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=10, integer=True))
    ax.grid(axis="x", color="#d4dadd", alpha=.8)
    ax.set_axisbelow(True)
    ax.spines[["right", "top"]].set_visible(False)
    ax.legend(loc="upper right", frameon=False, fontsize=9)
    figure.savefig(destination, metadata={"CreationDate": None})
    plt.close(figure)


def main():
    rows = []
    summary = {}
    for design, seeds in SEEDS.items():
        summary[design] = {}
        for strength, seed in zip(STRENGTHS, seeds):
            rng = np.random.default_rng(seed)
            measurements = []
            for rep in range(1, REPLICATIONS + 1):
                x, loadings = panel(rng, design, strength)
                diagnostics = first_crossings(x, loadings, rng)
                rows.append({"design": design, "strength": strength, "replication": rep,
                             "seed": seed, **diagnostics})
                measurements.append(diagnostics)
            summary[design][str(strength)] = {
                field: summarise([row[field] for row in measurements]) for field in measurements[0]
            }
    for folder in ("figures", "tables"):
        (ROOT / folder).mkdir(exist_ok=True)
    with (ROOT / "supplement" / "factor_panels.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {"p": P, "T": T, "k": K, "replications": REPLICATIONS, "seeds": SEEDS,
              "b": float(BASE_TOL), "python": platform.python_version(),
              "numpy": np.__version__, "matplotlib": matplotlib.__version__, "results": summary}
    (ROOT / "supplement" / "factor_summary.json").write_text(json.dumps(report, indent=2) + "\n")
    latex = []
    for design in SEEDS:
        for strength in STRENGTHS:
            rec = summary[design][str(strength)]
            projector = rec["projector"]
            lo, hi = projector["median_ci"]
            latex.append(f"{design.capitalize()} & {strength:.2f} & {rec['gap_ratio']['median']:.4f}"
                         f" & {rec['start_tangent']['median']:.1f} & {rec['bound_updates']['median']:g}"
                         f" & {rec['common']['median']:g} & {rec['ritz']['median']:g}"
                         f" & {projector['median']:g} & [{lo:g}, {hi:g}] " + r"\\")
    (ROOT / "tables" / "factor_iteration.tex").write_text("\n".join(latex) + "\n")
    make_figure(summary)


def redraw(destination):
    """Check the plotted quantiles against the archived panels and redraw the figure."""
    source = ROOT / "supplement"
    summary = json.loads((source / "factor_summary.json").read_text(encoding="utf-8"))["results"]
    with (source / "factor_panels.csv").open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    for strength in STRENGTHS:
        group = [row for row in rows
                 if row["design"] == "bounded" and float(row["strength"]) == strength]
        if sorted(int(row["replication"]) for row in group) != list(range(1, REPLICATIONS + 1)):
            raise ValueError(f"Incomplete factor panels at strength {strength}")
        for target in TARGETS:
            measured = summarise([int(row[target]) for row in group])
            archived = summary["bounded"][str(strength)][target]
            for key in ("p05", "median", "p95"):
                np.testing.assert_allclose(measured[key], archived[key], rtol=0, atol=1e-12)
    destination.parent.mkdir(parents=True, exist_ok=True)
    make_figure(summary, destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figure-only", type=Path, metavar="PDF",
                        help="Redraw from archived panel results without rerunning the experiment.")
    args = parser.parse_args()
    if args.figure_only:
        redraw(args.figure_only)
    else:
        main()
