"""Generate the manuscript figures directly from the archived result tables."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator

US = "us375"
GLOBAL = "global500"
PANELS = (US, GLOBAL)
PANEL_NAMES = {US: "US 375", GLOBAL: "Global 500"}
BLUE = "#176490"
ORANGE = "#A64612"
GRAY = "#565b60"
INK = "#263238"
GRID = "#d9dde1"
COLORS = {US: BLUE, GLOBAL: ORANGE}
MARKERS = {US: "o", GLOBAL: "s"}
HARD = "hard_1"
FLOORS = (0.001, 0.01, 0.05, 0.10)
MULTIPLIERS = (0.5, 1, 1.5, 2, 3)
METHODS = (
    ("equal", "Equal weights", "EW", "o"),
    ("sample", "Sample covariance", "S", "s"),
    ("linear", "Ledoit–Wolf linear", "LW", "D"),
    ("nonlinear", "Analytical nonlinear", "NL", "v"),
    ("diagonal", "Diagonal-residual factor", "DR", "P"),
    ("hard_1_blend_0.05", "Diagonally blended POET", "DB", "^"),
    ("hard_1_projection_0.05", "Nearest-correlation repair", "CP", "h"),
    ("soft_3_raw", "Unrepaired soft 3.0", "ST", "X"),
)
META = {"Creator": "Reproducible Matplotlib analysis", "CreationDate": None, "ModDate": None}

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Liberation Serif", "DejaVu Serif"],
    "font.size": 8.5,
    "mathtext.fontset": "stix",
    "axes.labelsize": 8.5,
    "axes.titlesize": 8.5,
    "axes.edgecolor": "#53575a",
    "axes.labelcolor": INK,
    "axes.linewidth": 0.55,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "text.color": INK,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "xtick.major.width": 0.5,
    "ytick.major.width": 0.5,
    "legend.fontsize": 7.7,
    "legend.frameon": False,
    "legend.handletextpad": 0.5,
    "lines.linewidth": 1.15,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
    "svg.hashsalt": "covariance-paper-figure",
    "savefig.facecolor": "white",
})


def records(root, name):
    with (root / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def metrics(root):
    rows = records(root, "grid_metrics.csv")
    data = {(r["panel"], r["method"]): r for r in rows}
    assert len(data) == len(rows) == 190
    return data


def threshold_rows(data, panel, rule):
    rows = sorted(
        (r for (p, _), r in data.items() if p == panel and r["repair"] == "raw" and r["threshold"] == rule),
        key=lambda r: float(r["multiplier"]),
    )
    assert tuple(float(r["multiplier"]) for r in rows) == MULTIPLIERS
    assert all(int(r["months"]) == 312 for r in rows)
    return rows


def eligibility(rows):
    return [100 * int(r["eligible_months"]) / int(r["months"]) for r in rows]


def axis(ax, grid="y"):
    ax.grid(axis=grid, which="major", color=GRID, lw=.5)
    ax.set_axisbelow(True)


def title(ax, text):
    ax.set_title(text, loc="left", fontweight="bold", pad=5)


def percentage_y(ax):
    ax.set_ylim(-6, 105)
    ax.yaxis.set_major_locator(MultipleLocator(25))
    ax.set_ylabel("Eligible windows (%)")
    axis(ax)


def annotate_count(ax, x, height, eligible, denominator, color=INK):
    ax.annotate(f"{eligible}/{denominator}", (x, height), xytext=(0, 4), textcoords="offset points",
                ha="center", va="bottom", color=color, fontsize=8)


def save(fig, path, title_text, all_formats):
    fig.savefig(path.with_suffix(".pdf"), metadata={**META, "Title": title_text})
    if all_formats:
        fig.savefig(path.with_suffix(".svg"), metadata={"Title": title_text, "Date": None})
        fig.savefig(path.with_suffix(".png"), dpi=450, metadata={"Title": title_text})
    plt.close(fig)


def a(data, _):
    fig, ax = plt.subplots(figsize=(3.42, 2.38), layout="constrained")
    for p in PANELS:
        for rule in ("hard", "soft"):
            rows = threshold_rows(data, p, rule)
            hard = rule == "hard"
            ax.plot(MULTIPLIERS, eligibility(rows), marker=MARKERS[p], color=COLORS[p],
                    label=f"{PANEL_NAMES[p]}, {rule}", ls="--" if hard else "-",
                    ms=(6.3 if p == US else 3.4) if hard else 4.0,
                    lw=(2.0 if p == US else 0.85) if hard else 1.18,
                    fillstyle="none" if hard else "full",
                    dashes=([3, 1.5] if p == US else [1, 2.1]) if hard else ())
    percentage_y(ax)
    ax.set_xlim(.38, 3.12)
    ax.set_xticks(MULTIPLIERS)
    ax.set_xlabel("Threshold multiplier")
    handles, labels = ax.get_legend_handles_labels()
    ax.legend([handles[i] for i in (0, 2, 1, 3)], [labels[i] for i in (0, 2, 1, 3)],
              loc="upper left", handlelength=2.2, labelspacing=.24)
    return fig


def b(data, _):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.55), layout="constrained", sharey=True)
    for p, ax in zip(PANELS, axes):
        for rule, color, marker in (("soft", COLORS[p], "o"), ("hard", GRAY, "s")):
            rows = threshold_rows(data, p, rule)
            x = [100 * float(r["median_residual_density"]) for r in rows]
            y = eligibility(rows)
            ax.plot(x, y, color=color, marker=marker, label=rule.capitalize(), ms=4.5,
                    ls="-" if rule == "soft" else "--", fillstyle="full" if rule == "soft" else "none")
            if rule == "soft":
                for m, xx, yy in zip(MULTIPLIERS, x, y):
                    ax.annotate(f"{m:g}", (xx, yy), xytext=(4, (5 if m <= 1.5 else -11)),
                                textcoords="offset points", ha="left", fontsize=7.6, color=color)
        if p == US:
            percentage_y(ax)
        else:
            axis(ax)
        ax.set_xscale("log")
        ax.set_xlim(.12, 72)
        ax.set_xticks([.2, 1, 5, 20, 50])
        ax.xaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
        ax.set_xlabel("Median retained off-diagonals (%)")
        title(ax, f"({'a' if p == US else 'b'}) {PANEL_NAMES[p]}")
        ax.legend(loc="center right")
    return fig


def c(_, root):
    singles = {
        r["case"]: (int(r["eligible_months"]), int(r["months"]))
        for r in records(root, "control_results_by_panel.csv")
        if r["period"] == "all" and r["p"] == "100" and r["method"] == "poet"
    }
    mixed = [
        (int(r["eligible_months"]), int(r["months"]))
        for r in records(root, "nested_results_by_panel.csv")
        if r["period"] == "all" and r["p"] == "100" and r["method"] == "poet"
    ]
    assert len(mixed) == 12 and len(set(mixed)) == 1
    counts = [singles["control_investment_p100"], singles["control_profitability_p100"], mixed[0]]
    fig, ax = plt.subplots(figsize=(3.42, 2.22), layout="constrained")
    y = [100 * k / n for k, n in counts]
    for i, (h, (k, n)) in enumerate(zip(y, counts)):
        ax.bar(i, h, width=.52, color=(BLUE, "#758a95", "white")[i], edgecolor=INK, linewidth=.55)
        if h == 0:
            ax.plot(i, 0, "o", mfc="white", mec=INK, ms=3.8, zorder=5)
        annotate_count(ax, i, h, k, n)
    ax.set_ylim(-2, max(y) * 1.25)
    ax.yaxis.set_major_locator(MultipleLocator(10))
    ax.set_xticks(range(3), ["Size /\ninvestment", "Size / operating\nprofitability", "Mixed family\n(12 draws)"])
    ax.set_ylabel("Eligible windows (%)")
    axis(ax)
    return fig


def d(data, _):
    fig, ax = plt.subplots(figsize=(3.42, 2.27), layout="constrained")
    vals = np.array([[100 * float(data[p, f"{HARD}_{mode}_0.05"]["median_relative_correlation_change"])
                      for p in PANELS] for mode in ("blend", "projection")])
    for i, (v, name, color, hatch) in enumerate(zip(vals, ("Diagonal blend", "Nearest-correlation repair"), (BLUE, "white"), ("", "///"))):
        x = np.arange(2) + (.17 if i else -.17)
        ax.bar(x, v, width=.31, facecolor=color, edgecolor=BLUE if not i else ORANGE, hatch=hatch, lw=.8, label=name)
        for xx, yy in zip(x, v):
            ax.annotate(f"{yy:.2f}", (xx, yy), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom")
    ax.set_xticks(range(2), [PANEL_NAMES[p] for p in PANELS])
    ax.set_ylabel("Median relative change (%)")
    ax.set_ylim(0, vals.max() * 1.28)
    axis(ax)
    ax.legend(loc="upper left")
    return fig


def method_color(key):
    return BLUE if "blend" in key else ORANGE if "projection" in key else GRAY


def e(data, _):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), layout="constrained", sharey=True)
    for p, ax in zip(PANELS, axes):
        for i, (key, _, _, marker) in enumerate(METHODS):
            v = float(data[p,key]["annualized_volatility_pct"])
            ax.plot(v, i, marker=marker, ms=4.8, color=method_color(key), ls="none")
            ax.annotate(f"{v:.2f}", (v, i), xytext=(4, 0), textcoords="offset points", va="center", fontsize=7.6)
        ax.set_yticks(range(len(METHODS)), [m[1] for m in METHODS], fontsize=7.9)
        ax.set_xlim(0, 24.9)
        ax.xaxis.set_major_locator(MultipleLocator(5))
        ax.set_xlabel("Annualised gross volatility (%)")
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        axis(ax, "x")
        title(ax, f"({'a' if p == US else 'b'}) {PANEL_NAMES[p]}")
    axes[0].invert_yaxis()
    return fig


def forest(root, months):
    contrasts = (
        (f"{HARD}_blend_0.05", "Diagonal blend"),
        ("diagonal", "Diagonal-residual factor"),
        ("linear", "Ledoit–Wolf linear"),
        ("sample", "Sample covariance"),
    )
    matching = [
        r for r in records(root, "paired_intervals.csv")
        if r["compared"] == f"{HARD}_projection_0.05" and int(r["block_months"]) == months
        and r["reference"] in dict(contrasts)
    ]
    paths = {(r["panel"], r["reference"]): r for r in matching}
    assert len(paths) == len(matching) == 8 and all(int(r["bootstrap_reps"]) == 3000 for r in matching)
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.28), layout="constrained", sharey=True, sharex=True)
    for p, ax in zip(PANELS, axes):
        ax.axvline(0, color=GRAY, ls="--", lw=.85)
        for y, (key, _) in enumerate(contrasts):
            r = paths[p,key]
            lo, v, hi = [float(r[k]) for k in ("low_pp", "difference_pp", "high_pp")]
            assert lo <= v <= hi
            ax.errorbar(v, y, xerr=[[v-lo], [hi-v]], color=COLORS[p], lw=1.12,
                        fmt=MARKERS[p], ms=4.2, capsize=2, capthick=.9)
        ax.set_yticks(range(len(contrasts)), [label for _,label in contrasts])
        ax.set_ylim(3.55, -.55)
        ax.set_xlabel("Volatility difference (percentage points)")
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        ax.xaxis.set_major_locator(MultipleLocator(.2))
        axis(ax, "x")
        title(ax, f"({'a' if p == US else 'b'}) {PANEL_NAMES[p]}")
    return fig


def g(data, _):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), layout="constrained")
    for p, ax in zip(PANELS, axes):
        for mode, color, marker, ls, label in (
            ("blend", BLUE, "o", "--", "Diagonal blend"),
            ("projection", ORANGE, "s", "-", "Nearest-correlation repair"),
        ):
            y = [float(data[p, f"{HARD}_{mode}_{floor:g}"]["annualized_volatility_pct"]) for floor in FLOORS]
            ax.plot(FLOORS, y, color=color, marker=marker, ls=ls, ms=4, label=label)
        ax.axvline(.05, color=GRAY, lw=.7, ls=":")
        ax.set_xscale("log")
        ax.set_xticks(FLOORS, ["0.001", "0.01", "0.05", "0.10"])
        ax.set_xlim(.0008, .14)
        ax.set_xlabel("Correlation eigenvalue floor")
        ax.set_ylabel("Annualised gross volatility (%)")
        ax.ticklabel_format(axis="y", useOffset=False)
        axis(ax)
        title(ax, f"({'a' if p == US else 'b'}) {PANEL_NAMES[p]}")
    axes[0].legend(loc="upper left", fontsize=7.3)
    return fig


def h(data, _):
    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.12), layout="constrained",
                            gridspec_kw={"height_ratios": [1, 1.20]})
    offsets = {US: {"S":(6,-2), "LW":(2,-11), "NL":(-4,-7), "DR":(6,5),
                    "DB":(-6,1), "CP":(6,5), "ST":(-6,4)},
               GLOBAL: {"S":(2,-11), "LW":(-2,-11), "NL":(-3,6), "DR":(-5,-1),
                        "DB":(-3,-8), "CP":(6,5), "ST":(6,7)}}
    for j, p in enumerate(PANELS):
        full, zoom = axes[:, j]
        observations = []
        for key, _, tag, marker in METHODS:
            row = data[p,key]
            x,y = [float(row[k]) for k in ("mean_monthly_one_way_turnover_pct", "annualized_volatility_pct")]
            full.plot(x, y, marker=marker, ms=4.3, color=method_color(key), ls="none")
            if tag == "EW":
                full.annotate("Equal weights", (x,y), xytext=(5,1), textcoords="offset points", va="center")
            else:
                observations.append((x,y))
                zoom.plot(x, y, marker=marker, ms=5.0, color=method_color(key), ls="none")
                dx,dy = offsets[p][tag]
                zoom.annotate(tag, (x,y), xytext=(dx,dy), textcoords="offset points",
                              color=method_color(key), ha="left" if dx > 0 else "right",
                              va="center", fontsize=8.2)
        full.set_xlim(0, 21.7)
        full.xaxis.set_major_locator(MultipleLocator(5))
        full.set_ylim((14.55, 22.05) if p == US else (8.7,18.3))
        xmin, ymin = np.min(observations, axis=0)
        xmax, ymax = np.max(observations, axis=0)
        full.add_patch(plt.Rectangle((xmin-.6, ymin-.04), xmax-xmin+1.2, ymax-ymin+.08,
                                     linewidth=.6, edgecolor="#62676b", linestyle=":", facecolor="none"))
        zoom.set_xlim(xmin-.6, xmax+.8)
        zoom.set_ylim((15.13,15.405) if p == US else (9.17,9.85))
        zoom.set_xlabel("Mean monthly one-way turnover (%)")
        for ax in (full,zoom):
            ax.set_ylabel("Annualised gross volatility (%)")
            ax.ticklabel_format(axis="y", useOffset=False)
            axis(ax, "both")
        title(full, f"({'a' if p == US else 'b'}) {PANEL_NAMES[p]}")
        title(zoom, f"({'c' if p == US else 'd'}) {PANEL_NAMES[p]}, detail")
    return fig


def i(_, root):
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5), layout="constrained", sharey=True)
    methods = ("poet", "coordinates", "projector", "gram")
    for panel_index, p in enumerate(PANELS):
        rows = records(root, f"{p}_rebalance_diagnostics.csv")
        daily = records(root, f"{p}_daily_strategy_returns.csv")
        assert len(daily) == 6538
        baseline = np.array([float(r["poet_repaired"]) for r in daily]).std(ddof=1) * np.sqrt(252) * 100
        for row_idx, method in enumerate(methods):
            group = [r for r in rows if r["method"] == method]
            assert len(group) == 312
            if row_idx == 0:
                error = 0.0
                assert all(r["relative_frobenius_vs_exact_poet"] == "nan" for r in group)
            else:
                error = 100 * np.median([float(r["relative_frobenius_vs_exact_poet"]) for r in group])
            realised = np.array([float(r[method+"_repaired"]) for r in daily]).std(ddof=1) * np.sqrt(252) * 100
            for ax, value in zip(axes, (error, (realised-baseline)*100)):
                ax.plot(value, row_idx + (-.11 if p == US else .11), marker=MARKERS[p],
                        color=COLORS[p], ms=4.5, ls="none")
    for ax, title_text, label in zip(
        axes, ("(a) Before covariance repair", "(b) After covariance repair"),
        ("Median relative covariance difference (%)", "Volatility difference from repaired exact POET (bp)"),
    ):
        title(ax, title_text)
        ax.set_xlabel(label)
        ax.set_yticks(range(4), ["Exact POET", "Eigenvector coordinates", "Projector", "Gram matrix"])
        ax.spines["left"].set_visible(False)
        ax.tick_params(axis="y", length=0)
        axis(ax, "x")
        ax.set_ylim(3.48, -.5)
        ax.axvline(0, color=GRAY, ls=":", lw=.75)
    axes[0].set_xlim(-.13, 2.03)
    axes[1].set_xlim(-.36, 4.55)
    axes[1].legend(handles=[Line2D([0],[0], marker=MARKERS[p], color=COLORS[p], ls="none", label=PANEL_NAMES[p])
                            for p in PANELS], loc="upper right")
    return fig


def j(_, root):
    # All methods start from the same rotation within a panel and shape.
    methods = (("subtractive", "Subtractive"),
               ("projected", "Projected"),
               ("projected_subtractive_diagonal", "Hybrid"),
               ("least_squares", "Least squares"),
               ("one_more_update", "Extra update"))
    rows = [r for r in records(root, "rotation_residual_panels.csv")
            if r["cohort"] == "archived_selection" and r["threshold"] == "hard"
            and float(r["multiplier"]) == 1]
    rows += records(root, "refit_rotations.csv")
    assert len(rows) == 1000
    target = np.sqrt(np.log(500) / 252) / np.sqrt(3 * 500)
    np.testing.assert_allclose([float(r["projector_error"]) for r in rows], target, rtol=1e-8)
    fig, ax = plt.subplots(figsize=(3.45, 2.76))
    fig.subplots_adjust(left=.239, right=.976, top=.86, bottom=.167)
    locations = np.array([4.9, 3.9, 2.9, 1.06, .06])
    for shape, shift, colour, face, hatch in (
        ("diffuse", .201, BLUE, BLUE, None),
        ("concentrated", -.201, ORANGE, "white", "////"),
    ):
        counts = []
        for method, _ in methods:
            subset = [r for r in rows if r["shape"] == shape and r["residual"] == method]
            assert sorted(int(r["rep"]) for r in subset) == list(range(1, 101))
            assert all(int(r["eligible"]) == (float(r["minimum_eigenvalue"]) > 1e-8)
                       for r in subset)
            counts.append(sum(int(r["eligible"]) for r in subset))
        bars = ax.barh(locations + shift, counts, height=.303, facecolor=face,
                       edgecolor=colour, lw=.7, hatch=hatch, label=shape.capitalize())
        ax.bar_label(bars, padding=2.25, fontsize=7.7)
    for y, heading in ((5.66, "Common covariance held fixed"), (1.83, "Common covariance re-estimated")):
        ax.text(-.292, y, heading, va="center", transform=ax.get_yaxis_transform(),
                fontsize=8.6, fontweight="bold", bbox=dict(fc="white", ec="none", pad=1.4))
    ax.set_yticks(locations, [name for _, name in methods])
    ax.set_ylim(-.55, 6.06)
    ax.set_xlim(0, 114)
    ax.xaxis.set_major_locator(MultipleLocator(25))
    ax.tick_params(axis="y", length=0, pad=4)
    ax.set_xlabel("Positive-definite estimates out of 100", labelpad=2)
    ax.legend(loc="lower center", bbox_to_anchor=(.37, 1.012), ncols=2, borderaxespad=0,
              handlelength=1.65, columnspacing=1.9, fontsize=8.3)
    axis(ax, "x")
    return fig


def k(*_):
    fig, ax = plt.subplots(figsize=(7.0, 4.28))
    fig.subplots_adjust(left=.01, right=.99, top=.97, bottom=.04)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.set_axis_off()

    def box(x, y, w, h, text, detail=None, prospective=False):
        bounds = FancyBboxPatch((x-w/2, y-h/2), w, h, boxstyle="round,pad=0.006,rounding_size=0.008",
                               fc="white", ec=ORANGE if prospective else BLUE,
                               linewidth=.8, linestyle="--" if prospective else "-")
        ax.add_patch(bounds)
        ax.text(x, y+(.014 if detail else 0), text, ha="center", va="center", fontweight="bold",
                fontsize=8.2, color=INK)
        if detail:
            ax.text(x, y-.018, detail, ha="center", va="center", fontsize=7.6, color=GRAY)
        return bounds

    def arrow(point1, point2, prospective=False):
        ax.annotate("", xy=point2, xytext=point1, arrowprops={
            "arrowstyle": "->", "lw": .74, "color": ORANGE if prospective else GRAY,
            "linestyle": "--" if prospective else "-", "shrinkA": 0, "shrinkB": 0})

    box(.32,.93,.42,.085,"Observations and data access","Sampling variability, input representation")
    box(.32,.79,.42,.085,"Classical factor extraction","Eigenpairs or leading subspace")
    box(.77,.79,.40,.085,"Prospective quantum factor route","State preparation, computation, readout", True)
    box(.32,.65,.42,.085,"Common-component reconstruction","Classical outputs and approximation error")
    box(.32,.51,.42,.085,"Residual covariance and thresholding","Coordinatewise comparisons")
    box(.32,.37,.42,.085,"Structural feasibility","PSD or positive-definite criterion for the task")
    box(.77,.37,.40,.085,"Covariance repair, if required","Spectrum, solver iterations, storage")
    box(.32,.23,.42,.085,"Statistical or portfolio decision","Decision-specific accuracy and optimisation")
    box(.32,.09,.42,.085,"Evaluation and output","Observed risk and numerical diagnostics")
    for top, bottom in zip((.93,.79,.65,.51,.37,.23),(.79,.65,.51,.37,.23,.09)):
        arrow((.32,top-.049),(.32,bottom+.05))
    ax.annotate("", xy=(.77,.84), xytext=(.54,.93), arrowprops={
        "arrowstyle": "->", "lw": .74, "color": ORANGE, "linestyle": "--",
        "connectionstyle": "angle,angleA=0,angleB=90,rad=4", "shrinkA": 0, "shrinkB": 0})
    arrow((.77,.74),(.54,.65),True)
    arrow((.54,.37),(.56,.37))
    arrow((.77,.32),(.54,.23))
    ax.text(.77,.11,"Solid lines show classical steps.\nDashed lines show the proposed quantum route.",
            ha="center",va="center",color=GRAY,fontsize=8)
    return fig


FIGURES = {
    "a_threshold_eligibility": (a, "Eligibility by threshold rule and multiplier"),
    "b_sparsity_eligibility": (b, "Residual sparsity and covariance feasibility"),
    "c_composition": (c, "Positive definiteness at fixed panel dimension"),
    "d_repair_magnitude": (d, "Magnitude of variance-preserving correlation repair"),
    "e_volatility": (e, "Historical gross volatility across portfolio strategies"),
    "f_paired_bootstrap": (lambda _, root: forest(root, 3), "Nearest-correlation repair minus each comparator, three-month blocks"),
    "f6_paired_bootstrap": (lambda _, root: forest(root, 6), "Nearest-correlation repair minus each comparator, six-month blocks"),
    "g_floor_sensitivity": (g, "Correlation eigenvalue floor sensitivity"),
    "h_volatility_turnover": (h, "Gross volatility and observed turnover"),
    "j_projector_rotations": (j, "Positive definiteness by construction and rotation direction"),
    "k_workflow": (k, "End-to-end covariance and statistical decision workflow"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    home = Path(__file__).resolve().parent
    parser.add_argument("--data", type=Path, default=home / "data")
    parser.add_argument("--out", type=Path, default=home / "exports")
    parser.add_argument("--include-auxiliary", action="store_true",
                        help="Add the archived historical perturbation diagnostic (i).")
    parser.add_argument("--all-formats", action="store_true",
                        help="Write 450-dpi PNG and editable SVG in addition to PDF.")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = metrics(args.data)
    selected = FIGURES.copy()
    if args.include_auxiliary:
        selected["i_numerical_perturbations"] = (
            i, "Auxiliary diagnostic from archived historical perturbations")
    for stem, (plot, title_text) in selected.items():
        fig = plot(data, args.data)
        save(fig, args.out / stem, title_text, args.all_formats)
    print(f"Generated {len(FIGURES)} publication figures"
          + (" and one auxiliary diagnostic" if args.include_auxiliary else "")
          + (" in PDF, PNG and SVG." if args.all_formats else " in PDF."))


if __name__ == "__main__":
    main()
