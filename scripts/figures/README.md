# Reproduce the figures

Run `python verify.py --figures` from the repository root after [installing the dependencies](../../README.md#reproduce-the-results). The command redraws the four article figures and nine supplement figures. The paths below are relative to `outputs/figures/`.

| Figure | PDF |
| --- | --- |
| Article 1 | `final/k_workflow.pdf` |
| Article 2 | `final/j_projector_rotations.pdf` |
| Article 3 | `factor_iteration.pdf` |
| Article 4 | `final/a_threshold_eligibility.pdf` |
| Supplement 1 | `conditioning.pdf` |
| Supplement 2 | `final/b_sparsity_eligibility.pdf` |
| Supplement 3 | `final/c_composition.pdf` |
| Supplement 4 | `final/d_repair_magnitude.pdf` |
| Supplement 5 | `final/e_volatility.pdf` |
| Supplement 6 | `final/f_paired_bootstrap.pdf` |
| Supplement 7 | `final/f6_paired_bootstrap.pdf` |
| Supplement 8 | `final/g_floor_sensitivity.pdf` |
| Supplement 9 | `final/h_volatility_turnover.pdf` |

[The factor iteration script](../../supplement/factor_iteration.py) checks the plotted quantiles against the simulated panels. [The conditioning script](../../supplement/conditioning_illustration.py) recomputes the two examples and their tables in a temporary directory during verification.

The verifier compares the PDFs with the [reference hashes](../../reference/figure_hashes.txt). A mismatch raises a warning by default. Use `python verify.py --strict-figures` to make a mismatch an error.

## Redraw the eleven figures in the final subdirectory

These commands require only the plotting dependencies.

```sh
python -m pip install -r scripts/figures/requirements.txt
python scripts/figures/generate_figures.py --out outputs/figures/final
```

To produce editable SVG and 450 dpi PNG copies as well, add `--all-formats`. To reproduce the historical perturbation diagnostic alongside the publication figures, add `--include-auxiliary`. Use a different output directory for that run. The auxiliary diagnostic is excluded from the publication set because the original perturbation settings are unavailable.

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

The reference environment uses Python 3.12, NumPy 2.3.5, Matplotlib 3.10.8, and FontTools 4.61.1. The Agg backend runs without a display. Matplotlib uses Liberation Serif when available, with DejaVu Serif as a fallback, and STIX for mathematics. PDFs embed the glyphs. Font substitution or a different rendering library may change spacing and file hashes.
