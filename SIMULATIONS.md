# Replicating the simulated panels

Run the commands below from the directory containing this file. The simulations generate their own data and require no historical returns, remote services or quantum hardware. The CPU reference environment is Python 3.12 with the four packages pinned in `requirements-simulations.txt`. A separate virtual environment is recommended.

## Verify the archived results

```sh
python -m pip install -r requirements-simulations.txt
python run_simulations.py
```

The runner sets the BLAS and OpenMP thread counts to one and runs four checks in a temporary copy. The checks cover the following items.

- `verify_diagnostics.py` recalculates rotation and calibration summaries from 1,380 and 1,500 records, respectively, and checks 300 standardised Gram diagnostics. It also verifies the refit bound and recalculates 37 summary rows from 3,700 refit experiment records. Repeated methods on the same panel are paired observations.
- `verify_consolidated.py` checks the portfolio tables, paired intervals, perturbations, residual screens, threshold conditions, update counts and query examples.
- `verify_nonlinear.py` compares nonlinear shrinkage against numerical quadrature on one full panel.
- `verify_results.py` checks finite examples of the matrix bounds, tests eligibility on the simulated panels and checks the linear shrinkage intensities against scikit-learn. These numerical checks do not prove the theoretical results.

## Regenerate the simulations

```sh
python run_simulations.py --rebuild simulation-rebuild
```

Choose a destination that does not already exist. The runner copies the Python scripts into it, generates fresh CSVs, JSON records, table rows and two diagnostic plots, then runs the four checks. It leaves the distributed results unchanged. The script lists the steps in dependency order and reports elapsed times. Allow considerably longer than the quick check, especially for the long-only portfolio optimisations. On the reference CPU the rotation replay took about 44 seconds and the calibration replay about 40 seconds. Execution times and last-digit floating-point results depend on the platform. The reported times describe classical replication only.

To rerun the residual, calibration and refit experiments separately, use the following commands. The output directories are independent of the archived results.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python supplement/rotation_residuals.py --out rotation-replay
python supplement/calibration_diagnostics.py --output-dir calibration-replay
python supplement/refit.py --out refit-replay
```

## Interpreting the outputs

The design uses 500 series, 252 observations and three factors. The main factor experiment contains 100 panels for each loading design and strength. `factor_iteration.py` specifies the six panel seeds. Exact sample POET uses the leading eigenpairs of the sample covariance. Eligibility requires the minimum eigenvalue of the assembled covariance to exceed `1e-8`. This criterion differs from positive definiteness of the thresholded residual alone.

| Files under `supplement/` | Quantities and comparisons |
| --- | --- |
| `factor_panels.csv`, `factor_summary.json` | Six design cells, first crossings of numerical tolerances and sampling errors. |
| `portfolio_panels_*.csv`, `portfolio_summary.csv`, `portfolio_comparison_*.csv` | Matrix loss, eligibility and risk by iteration. The fixed-three-update comparison uses matched eligible panels. |
| `decision_accuracy_panels.csv`, `task_comparison_summary.csv`, `all_panel_rule_summary.csv` | Population-whitened loss, long-only population variance and error in adjacent-spread variances. The all-panel rule checks updates three through six and falls back to equal weights. |
| `nonlinear_panels.csv`, `paired_comparisons.csv`, `allocation_design_*.csv` | Nonlinear shrinkage, paired contrasts and the full versus diagonal residual designs. Reallocation equals half the absolute weight differences summed over assets. |
| `tolerance_stress_*.csv`, `tolerance_validation_*.csv`, `calibration_diagnostic_*.csv` | Candidate grid, held-out evaluation and panelwise numerical error relative to sampling error. The 5% median-ratio check is retrospective. |
| `perturbation_shape_*.csv`, `rotation_rows.csv` | Dependence on perturbation shape, the selected row and the Schur complement for the three selected variables. |
| `rotation_residual_*.csv`, `rotation_residual_verification.json` | Paired residual experiments, checks against the original rotation records, support changes and eigenvalue tests. |
| `refit_panels.csv`, `refit_summary.csv` | Direct fits, least-squares fits and extra block updates. The iteration table uses all panels for each loading strength. |
| `residual_screening.csv`, `residual_certificates.csv`, `threshold_margin_summary.csv`, `product_trace.csv`, `standardised_gram_cost_*` | Screening, sufficient threshold margins, product traces and correlation-scale cost diagnostics. |
| `conditioning_grid.csv`, `checks.json`, `verification.json` | Conditioning example, numerical cost calculations and finite-case checks. |

The `tables/` directory contains intermediate LaTeX rows generated by the simulations. Plotting scripts for the publication figures are distributed separately within the replication package. The code licence is in `LICENSE-code.txt`.

## Residual support and pairing

In the original residual comparison, all methods within a replication share a sample covariance, rotated subspace and exact compression. Support is the set of unordered pairs of distinct variables with a nonzero thresholded residual entry. The comparison uses exact sample POET on that panel at the same thresholding rule and multiplier. Each construction uses its own diagonal to determine the scales. The hybrid takes projected off-diagonals and the subtractive diagonal.

- `changed_unordered_pairs` counts the symmetric difference of supports, including additions and deletions once each. A change in magnitude alone does not change support. The older field `residual_offdiagonal_retained` counts both triangles.
- `leading_row_zero_based` is the recorded coordinate paired with the largest retained eigenvalue in the concentrated construction. For diffuse rotations it is the same coordinate from the paired concentrated design. `changed_pairs_in_first_direction_row` counts support changes incident to this coordinate. `leading_row_retained_offdiagonal` counts all retained off-diagonal entries in that row.
- `maximum_raw_change_over_b` is the maximum absolute difference between the candidate and exact sample residual **before** thresholding, over all entries including diagonals, divided by `b = sqrt(log(p)/T)`.
- `excess_loss_pct` is 100 times the paired loss ratio minus 100. The matrix loss is computed even when the estimated covariance fails the eligibility check.

At the unit hard threshold, the 100 original concentrated rotations give the following checks.

| Residual | Eligible | Median changed pairs | Panels with unchanged support | Median changes in the selected row |
| --- | ---: | ---: | ---: | ---: |
| Subtractive | 6 | 46.5 | 0 | 32 |
| Projected | 100 | 0 | 73 | 0 |
| Projected with subtractive diagonal | 99 | 2 | 5 | 1 |

Both fresh cohorts use separate panel and direction seeds. For 30 panels the seeds are 7 and 730072. For 100 panels they are 20261209 and 20261210. At hard threshold multipliers 1 and 1.5 and soft multiplier 1, the respective subtractive eligibility counts are 5, 26 and 30 in the first cohort and 9, 91 and 100 in the second. Projection passes on all panels at each of the three settings. These cohorts are separate from the original 100 panels.

## Least-squares refitting

The experiment in `supplement/refit.py` uses 300 original bounded-loading panels and the 100-panel fresh cohort described above. Each fit uses the same hard threshold multiplier of one, with residual scales recomputed for that fit. All reference losses and common components come from exact sample POET on the same panel. The code regenerates the panels from the seeds and recomputes the direct fits, including the block iterations. For every least-squares fit it computes a thin QR factorisation of the score matrix XW. If Q is the resulting orthonormal score basis, the fitted common covariance is (XᵀQ)(XᵀQ)ᵀ/(T−1).

The 3,700 rows comprise four paired comparisons.

- **Block iteration** contributes 2,400 rows. Each of the 300 original panels has a direct fit and a refit after each of zero to three updates from the same random initial basis. The recorded update count excludes the final fit.
- **Original rotations** contribute 600 rows. Both shapes on the same 100 pervasive-factor panels have a direct fit, a refit and a further update followed by direct reconstruction. The extra update replaces W by an orthonormal basis of SW. All methods start with the same rotation within a panel and shape.
- **Fresh rotations** contribute 300 rows. The three methods use the fresh 100-panel cohort with concentrated rotations only.
- **Coordinate perturbations** contribute 400 rows. At unit coordinate tolerance, each of the 100 original pervasive-factor panels has Gaussian and random-sign errors. The direct fit uses the perturbed vectors with the exact sample eigenvalues. The other direct fits use the sample covariance compressed to the estimated subspace.

The entry error is the maximum absolute difference between the fitted and exact common components divided by b. For these subtractive estimates it is also the corresponding raw residual error. `entry_target` counts errors at most one in these units. `bound_in_b` is the upper bound from the boundary eigenvalue ratio and the input angle, scaled by b. `sin_phi` is computed in observation space. The code checks both inequalities before saving the results. The initial projector error and angles describe the basis before any additional update or refitting.

For block iterations the eligibility test uses Cholesky factorisation after subtracting 1e−8 times the identity. Minimum eigenvalues and counts of raw eigenvalues below −1e−8 are recorded for the imposed perturbations only. A blank field indicates an inapplicable or unreported quantity. The eligibility and entry-error counts use all panels and assess different conditions. The paired median loss includes ineligible estimates. No portfolio is fitted in this experiment.

To regenerate the article tables using the new calculation, copy `refit-replay/refit_panels.csv` and `refit-replay/refit_summary.csv` into the supplement directory of a separate working copy and run `python scripts/build_article_tables.py --out outputs/article` there. The archived figure inputs remain unchanged. The verification script checks the plotted values against the distributed panel records.

## Optional CUDA check

`gpu/` contains archived double-precision CPU–GPU Gram checks for the rotation and calibration panels. They used CuPy 13.6.0 and the environment recorded in the JSON files. The rotation archive predates the added support-count fields. The distributed rotation CSVs and their verification record were generated on CPU. To rerun the GPU checks, use a separate CUDA-compatible CuPy installation with NumPy, SciPy and Matplotlib.

```sh
python gpu/gpu_gram_check.py --out calibration-gpu.json
python supplement/rotation_residuals.py --gpu --out rotation-gpu
```

Only the sample covariance products use CUDA in these checks. The eigensolvers, thresholding and portfolio calculations run on CPU.
