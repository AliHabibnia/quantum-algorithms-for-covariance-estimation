"""Locate loss of positive definiteness after rotating three sample eigenvectors.

Run from the project root with: OPENBLAS_NUM_THREADS=1 python supplement/rotation_rows.py
"""
import numpy as np
from scipy.linalg import cholesky, eigvalsh, solve_triangular

from decision_accuracy import CUTOFF, NOISE_SEED, leading_eigenpairs
from factor_iteration import BASE_TOL, K, P, REPLICATIONS, SEEDS, T, panel
from perturbation_shapes import DIRECTION_SEEDS, projector_case
from portfolio_comparison import save_csv
from portfolio_iteration import PD_TOL, assemble


def lowest_eigenvalue(matrix):
    return float(eigvalsh(matrix, subset_by_index=(0, 0), check_finite=False)[0])


def diagnose(rep, sample, exact, common, selected, case, multiplier):
    estimate, residual, _ = assemble(sample, common, CUTOFF)
    # leading_eigenpairs returns eigenvalues in ascending order.
    row = selected[-1]
    others = np.arange(P) != row
    rest = np.setdiff1d(np.arange(P), selected)
    change = np.abs(common - exact) / BASE_TOL
    retained = residual[row, others]
    minimum = lowest_eigenvalue(estimate)
    record = dict(rep=rep, case=case, multiplier=multiplier, leading_row=int(row),
                  row_change_in_b=change[row, others].max(),
                  rest_change_in_b=change[np.ix_(rest, rest)].max(),
                  retained_off_diagonal=np.count_nonzero(retained),
                  minimum_eigenvalue=minimum, eligible=int(minimum > PD_TOL),
                  rest_minimum_eigenvalue=None, schur_minimum_eigenvalue=None)
    if case == 'concentrated' and multiplier == 1.0:
        block = estimate[np.ix_(rest, rest)]
        cross = estimate[np.ix_(rest, selected)]
        target = estimate[np.ix_(selected, selected)]
        factor = cholesky(block, lower=True, check_finite=False)
        whitened = solve_triangular(factor, cross, lower=True, check_finite=False)
        schur_min = lowest_eigenvalue(target - whitened.T @ whitened)
        rest_min = lowest_eigenvalue(block)
        # The Schur complement tests definiteness about zero. Confirm separately
        # that the simulation eligibility cutoff gives the same classification.
        assert rest_min > PD_TOL
        assert (schur_min > 0.0) == (minimum > 0.0) == (minimum > PD_TOL)
        record.update(rest_minimum_eigenvalue=rest_min, schur_minimum_eigenvalue=schur_min)
    return record


def main():
    rng = np.random.default_rng(SEEDS['bounded'][0])
    records = []
    for rep in range(1, REPLICATIONS + 1):
        data, _ = panel(rng, 'bounded', 1.0)
        rng.standard_normal((P, K))  # selection panels share the convergence starting draw
        sample = data.T @ data / (T - 1)
        values, basis = leading_eigenpairs(sample)
        exact = (basis * values) @ basis.T

        # Reuse the two direction streams from perturbation_shapes. The Gaussian
        # coordinate draw precedes the Gaussian projector draw in stress_cases.
        gaussian = np.random.default_rng(np.random.SeedSequence([NOISE_SEED, rep]))
        gaussian.standard_normal((P, K))
        diffuse, _ = projector_case(sample, basis, gaussian.standard_normal((P, K)), 1.0)
        chooser = np.random.default_rng(np.random.SeedSequence([DIRECTION_SEEDS['selection'][0], rep]))
        selected = chooser.permutation(P)[:K]
        direction = np.zeros((P, K))
        direction[selected, np.arange(K)] = 1.0
        records.append(diagnose(rep, sample, exact, exact, selected, 'exact', 0.0))
        records.append(diagnose(rep, sample, exact, diffuse, selected, 'diffuse', 1.0))
        for multiplier in (0.25, 1.0):
            common, _ = projector_case(sample, basis, direction, multiplier)
            records.append(diagnose(rep, sample, exact, common, selected, 'concentrated', multiplier))
    save_csv('rotation_rows.csv', records)


if __name__ == '__main__':
    main()
