# Historical portfolio results

From the replication package root, with NumPy installed, run

```bash
python historical/verify_historical.py --output outputs/historical.json
```

Omit `--output` to print the JSON report. A failed check produces a nonzero exit status. The script uses the archived CSV files and runs offline. To check the SHA-256 hashes of separately acquired source files, add `--vintage /path/to/zip-directory`. The directory must contain all 14 ZIP files named in `empirical/vintage_manifest.json`. A later release at the same URL may differ. The default run checks the manifest structure only.

## What the report verifies

| Input | Calculation |
|---|---|
| Daily strategy returns and monthly diagnostics in `scripts/figures/data/` | For US 375 and Global 500, check date ordering and the correspondence of 6,538 daily returns to 312 holding periods. Compute annualised gross volatility and average turnover for all 13 supplied strategies per panel. Match the five benchmarks, hard thresholding at multiplier 1, and its diagonal blend at floor 0.05 to the grid. |
| Perturbation series | Reconstruct both panels of the numerical perturbation figure. Take the median of the monthly relative Frobenius discrepancies before repair. Compare volatility after repair with that of the repaired exact sample POET estimator in basis points. |
| `empirical/grid_metrics.csv` | Check the 190 rows for coverage, consistency of eligibility and fallback counts, reported floor and solver diagnostics, and agreement of summaries across related settings. |
| `empirical/paired_intervals.csv` | Recompute all 224 volatility differences from the grid. Recompute the 12 intervals with both daily paths available, comparing the reference blend with linear shrinkage, sample covariance and diagonal residuals for each panel and block length. |
| Nested panels and single-family controls | Recompute all 117 nested summary rows from the 975 panel-level rows. Compare both copies of the 78 control rows. |

Annualised gross volatility in percent is the daily sample standard deviation times 100 times the square root of 252. Turnover is 100 times the mean of the 311 monthly one-way turnover observations after initial funding. The paired circular bootstrap draws complete holding periods in three- or six-month blocks. Each panel and block length starts with NumPy seed 20261208. The script combines monthly counts, sums and sums of squares over 3,000 paired draws and uses the 2.5% and 97.5% quantiles of the volatility differences. Numerical comparisons with archived statistics use absolute tolerance 1e-10 in the reported units.

## Limits of this replay

The supplied paths cover 14 of 190 grid rows across both panels. The other 12 paths are perturbation experiments outside the grid. For the remaining 176 grid rows and 212 interval estimates, this script checks the supplied summaries only. It cannot recover those interval endpoints from point estimates. Monthly turnover and covariance discrepancies are aggregated from recorded diagnostics. Reconstructing them from holdings or fitted covariance matrices requires earlier inputs. This script does not refit the portfolios or download source data.
