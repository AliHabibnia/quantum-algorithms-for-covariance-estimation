"""Summarise the simulated estimates and export the manuscript table bodies."""
import csv
import numpy as np

from factor_iteration import ROOT, REPLICATIONS, STRENGTHS

DATA = ROOT / "supplement"
TABLES = ROOT / "tables"
PATHS = [str(i) for i in range(15)] + ["crossing", "exact", "sample"]
METRICS = (
    "entry_in_b", "relative_frobenius", "residual_operator", "full_inverse_operator",
    "unrestricted_variance_ratio", "long_only_variance_ratio", "max_entry",
    "long_only_oracle", "unrestricted_oracle", "sample_excess_bound_ratio",
)


def median(rows, metric):
    values = [float(row[metric]) for row in rows if np.isfinite(float(row[metric]))]
    return float(np.median(values)) if values else None


def summarise(rows, exact):
    paired_loss = [100 * (float(row["relative_frobenius"]) /
                          float(exact[row["rep"]]["relative_frobenius"]) - 1) for row in rows]
    paired_risk = []
    matched_exact = []
    for row in rows:
        risk = float(row["long_only_variance_ratio"])
        exact_risk = float(exact[row["rep"]]["long_only_variance_ratio"])
        if np.isfinite(risk) and np.isfinite(exact_risk):
            matched_exact.append(exact_risk)
            paired_risk.append(100 * (risk / exact_risk - 1))
    valid_gaps = [float(row["relative_duality_gap"]) for row in rows
                  if np.isfinite(float(row["relative_duality_gap"]))]
    return dict(panels=len(rows), positive_definite=sum(int(r["positive_definite"]) for r in rows),
                long_only_solved=len(valid_gaps), clipped_cases=sum(int(r["clipped_scales"]) > 0 for r in rows),
                reached_entry=sum(float(r["entry_in_b"]) <= 1 for r in rows),
                paired_loss_excess_pct=float(np.median(paired_loss)),
                matched_exact_long_only_ratio=float(np.median(matched_exact)) if matched_exact else None,
                paired_long_only_excess_pct=float(np.median(paired_risk)) if paired_risk else None,
                max_relative_duality_gap=max(valid_gaps) if valid_gaps else None,
                **{metric: median(rows, metric) for metric in METRICS})


def display(value, decimals=3):
    if value is None:
        return "--"
    return f"{value:.{decimals}f}"


def write_body(name, rows):
    with (TABLES / (name + ".tex")).open("w") as target:
        for values in rows:
            target.write(" & ".join(values) + r" \\" + "\n")


def main():
    records = []
    lookup = {}
    for s in STRENGTHS:
        with (DATA / f"portfolio_panels_{s:g}.csv").open() as source:
            raw = list(csv.DictReader(source))
        for constant, labels in [(1., PATHS), (1.5, ["2", "3", "exact"])]:
            eligible = [r for r in raw if float(r["threshold_constant"]) == constant]
            exact = {r["rep"]: r for r in eligible if r["iterate"] == "exact"}
            for label in labels:
                if label == "crossing":
                    subset = [r for r in eligible if r["first_entry"] == "1"]
                else:
                    subset = [r for r in eligible if r["iterate"] == label]
                assert len(subset) == len({r["rep"] for r in subset}) == REPLICATIONS
                record = dict(strength=s, threshold_constant=constant, iterate=label, **summarise(subset, exact))
                if label == "sample":
                    record["reached_entry"] = None
                lookup[s, constant, label] = record
                records.append(record)
    with (DATA / "portfolio_summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    TABLES.mkdir(exist_ok=True)
    names = {"crossing":"First entry target","exact":"Exact POET","sample":r"$S$"}
    for name,metrics in [("portfolio_losses", ("relative_frobenius","residual_operator","full_inverse_operator")),
                         ("portfolio_risks", ("positive_definite","unrestricted_variance_ratio","long_only_variance_ratio"))]:
        table = []
        for m in PATHS:
            cells = [names.get(m,m)]
            for s in STRENGTHS:
                r = lookup[s,1.,m]
                for metric in metrics:
                    value = r[metric]
                    if metric == "positive_definite":
                        cells.append(str(value))
                    else:
                        cells.append(display(value, 2 if metric.endswith("operator") else 3))
            table.append(cells)
        write_body(name,table)


if __name__ == "__main__":
    main()
