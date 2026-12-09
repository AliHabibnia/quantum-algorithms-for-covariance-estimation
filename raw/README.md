# Optional historical re-estimation

The re-estimation script uses the original Kenneth French data files listed in the [data manifest](../empirical/vintage_manifest.json) to construct the two main panels. It follows the archived window, threshold and resampling conventions. It supplies an independent nearest-correlation solver and uses augmented nonnegative least squares for long-only allocations.

The repository does not include the original data files. The full re-estimation has yet to be verified against those files. Files downloaded from the same URLs at a later date may differ. The script checks the files for each panel before estimating that panel. A missing file or a SHA-256 mismatch stops the run. Keep replacement vintages separate from this experiment.

## Run from the replication root

Python 3 with NumPy and SciPy is sufficient. The tests used Python 3.12, NumPy 2.3.5 and SciPy 1.17.0. For many small eigensolves, limiting BLAS to one thread per process can be faster. On Linux or macOS use `export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` before running.

Run the local checks without any provider ZIPs.

```sh
python raw/test_replay.py
```

The test exercises a synthetic ZIP and the hash guard, all 90 threshold and repair settings on a small simulated window, an analytic projection example, long-only weights and portfolio drift. It checks six paired blend contrasts per panel against archived intervals using supplied daily paths. These checks do not test the absent historical inputs.

Place the unopened ZIPs in a single directory using the manifest filenames. US 375 uses the first nine entries. Global 500 uses all 14. Replace `/path/to/vintages` below with that directory. Choose one mode. Each command uses both panels unless `--panel us375` or `--panel global500` is added.

```sh
python raw/replay.py --dataset /path/to/vintages --out outputs/rerun --mode diagnostics
python raw/replay.py --dataset /path/to/vintages --out outputs/rerun --mode reference
python raw/replay.py --dataset /path/to/vintages --out outputs/rerun --mode grid
```

| Mode | Coverage per panel |
| --- | --- |
| diagnostics | All 312 windows for 10 unrepaired settings and 40 diagonal blends. Compares eligibility and fallback counts, residual density, minimum eigenvalues, blend weights and relative Frobenius changes where applicable. |
| reference | Adds portfolios for equal weights, the sample covariance, diagonal residuals, soft 3, hard 1 blend and hard 1 projection at floor 0.05. Checks daily paths where available, realised volatility, turnover and 14 paired contrasts. |
| grid | Fits all 90 threshold and repair settings, plus equal weights, sample and diagonal residuals. Recomputes all 112 paired contrasts. The 12,480 projection problems per panel can make this mode expensive. |

Both portfolio modes reuse the supplied linear-shrinkage daily path for comparisons. Their outputs label it `archived_linear`. They do not refit linear or nonlinear shrinkage, the nested draws, single-family controls or separate perturbation experiments.

## Interpretation and files

The first value-weighted daily section of each family is aligned on common dates. Percent returns are converted to decimals. A 252-day window ends before each month's first trade. Gross daily returns start on the next trading day and include the next rebalance day before its close. Holdings drift between rebalances. The first allocation is excluded from turnover. The script validates all 6,538 evaluation dates and 312 holding-period labels against the archived daily files. It draws 3,000 paired circular block samples for each block length of three and six months, resetting NumPy's generator to seed 20261208 for each length.

Outputs go to `OUT/MODE/PANEL/`. Rerunning the same combination replaces those files. The file `diagnostics.csv` records monthly measurements. The file `comparisons.csv` lists the independently computed values, archived targets, absolute differences, tolerances and pass indicators. Portfolio modes also write `allocations.csv` with turnover and optimality gaps, and `daily.csv` with realised strategy returns. The program returns a nonzero exit status on any failed comparison. Inspect the discrepant rows before interpreting the output.

The reference targets are the supplied summary CSVs and available daily paths. A match to aggregate summaries cannot certify every monthly result. Projection uses a diagonal dual solved by L-BFGS with accelerated gradient refinement if needed, followed by diagonal normalisation in the shifted positive semidefinite cone. The solver checks the diagonal residual before normalisation and the floor afterward. Solver iterations and internal dual diagnostics are implementation-specific. This script does not reproduce the original solver's iteration record.

Counts must agree exactly. Differences in median diagnostics are checked at absolute tolerance 2e-9, or 1e-6 for projection. Volatility, turnover and interval endpoints use 1e-6 percentage points for nonprojection comparisons and 5e-4 percentage points for projection comparisons. Daily discrepancies are measured in decimal returns at 1e-7. These are numerical audit thresholds chosen for this implementation. They have not been calibrated against an end-to-end vintage run.
