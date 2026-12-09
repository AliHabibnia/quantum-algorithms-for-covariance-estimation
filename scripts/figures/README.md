# Reproduce the figures

Run these commands from the replication package root in a Python 3.12 environment.

```sh
python -m pip install -r scripts/figures/requirements.txt
python scripts/figures/generate_figures.py --out figures/final
```

The default run writes the 11 publication PDFs. To produce editable SVG and 450 dpi PNG copies as well, add `--all-formats`. To reproduce the historical perturbation diagnostic alongside the publication figures, add `--include-auxiliary`. Use a different output directory for that run. The auxiliary diagnostic is excluded from the publication set because the original perturbation settings are unavailable.

The script reads the archived CSV snapshots in `scripts/figures/data` unless `--data` specifies a replacement directory. It redraws the figures from these tables. The numerical experiments and historical estimates are separate stages of the analysis. To check the original inputs on a system with GNU coreutils, run the following from the package root.

```sh
(cd scripts/figures && sha256sum -c INPUT_SHA256SUMS)
```

## Inputs and conventions

| File prefix | Input and interpretation |
| --- | --- |
| a, b, d, e, g, h | `grid_metrics.csv` supplies the historical estimates for thresholding, repairs, volatility and turnover. The CSV method tag `projection` and the plot abbreviation CP designate nearest-correlation repair. |
| c | `control_results_by_panel.csv` and `nested_results_by_panel.csv` give counts for 100-series panels. |
| f, f6 | `paired_intervals.csv` gives paired volatility differences for three- and six-month blocks. Each contrast subtracts the comparator from the strategy with nearest-correlation repair. |
| j | `rotation_residual_panels.csv` supplies the 100 paired panels in the archived selection cohort. `refit_rotations.csv` supplies the corresponding 400 refit and additional-update records from `supplement/refit_panels.csv`. The script checks the panel IDs, the initial unit projector tolerance and the minimum-eigenvalue test for all ten cells at hard-threshold multiplier 1. The hybrid uses projected off-diagonals and the subtractive diagonal and scales. Here projection refers to residual construction before thresholding. |
| k | The workflow is a schematic drawn in the script. |
| i, auxiliary only | The two panels' `*_daily_strategy_returns.csv` and `*_rebalance_diagnostics.csv` give archived outcomes. The script redraws this diagnostic without simulating perturbations. |

The tested environment used Python 3.12.16, NumPy 2.3.5 and Matplotlib 3.10.8. The Agg backend runs without a display. Matplotlib uses Liberation Serif when available, with DejaVu Serif as a fallback, and STIX for mathematics. PDFs embed the glyphs. Font substitution or a different rendering library may change spacing and file hashes.
