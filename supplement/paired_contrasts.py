"""Paired median comparisons on the manuscript's 100 pervasive-factor panels."""
import csv
from pathlib import Path
from statistics import median

here = Path(__file__).resolve().parent
with (here / "decision_accuracy_panels.csv").open() as f:
    decisions = [row for row in csv.DictReader(f) if float(row["strength"]) == 1]
with (here / "nonlinear_panels.csv").open() as f:
    nonlinear = {int(row["rep"]): float(row["risk_ratio"])
                 for row in csv.DictReader(f) if float(row["strength"]) == 1}

measures = {
    "risk reduction diagonal vs exact, percent": [],
    "excess over oracle reduction diagonal vs exact, percent": [],
    "spread error sample minus exact, percentage points": [],
    "spread error sample minus linear shrinkage, percentage points": [],
    "risk increase nonlinear vs diagonal, percent": [],
}
for row in decisions:
    exact, diagonal = float(row["risk_exact"]), float(row["risk_diagonal"])
    sample = float(row["spread_pct_sample"])
    values = [
        100 * (1 - diagonal / exact),
        100 * (1 - (diagonal - 1) / (exact - 1)),
        sample - float(row["spread_pct_exact"]),
        sample - float(row["spread_pct_lw"]),
        100 * (nonlinear[int(row["rep"])] / diagonal - 1),
    ]
    for series, value in zip(measures.values(), values):
        series.append(value)

with (here / "paired_comparisons.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["paired_estimand", "panels", "median", "lower_rank40",
                     "upper_rank61", "positive", "negative"])
    for name, values in measures.items():
        assert len(values) == 100
        ordered = sorted(values)
        writer.writerow([name, len(values), median(values), ordered[39], ordered[60],
                         sum(v > 0 for v in values), sum(v < 0 for v in values)])
