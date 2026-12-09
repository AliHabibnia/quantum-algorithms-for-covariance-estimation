"""Compare direct spectral reconstruction, score regression and another block update.

Run from the replication root with one BLAS thread. Pass --out NEW_FOLDER
for an isolated rerun. The data streams and estimator functions are shared
with the paper's other experiments, but all fits below are recomputed.
"""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import median

import numpy as np
from scipy.linalg import cholesky, eigvalsh, solve_triangular

from decision_accuracy import (CUTOFF, FACTOR_VARIANCES, ID, NOISE_SEED,
                               coordinate_readout, covariance_loss, leading_eigenpairs)
from factor_iteration import BASE_TOL, K, P, REPLICATIONS, SEEDS, STRENGTHS, T, panel
from perturbation_shapes import DIRECTION_SEEDS, POPULATION_RESIDUAL
from portfolio_iteration import PD_TOL, assemble
from rotation_residuals import FRESH_COHORTS, rotated_basis, write_csv


def score_fit(x, w):
    """Least-squares covariance without forming the normal-equations inverse."""
    q, r = np.linalg.qr(x @ w, mode="reduced")
    if np.linalg.matrix_rank(r) != K:
        raise ValueError("Rank-deficient scores in a full-rank comparison")
    a = (x.T @ q) / np.sqrt(T - 1)
    return a @ a.T, q


def direct_fit(sample, w):
    return w @ (w.T @ (sample @ w)) @ w.T


def rotations(v, rep, seed, include_diffuse):
    if include_diffuse:
        rng = np.random.default_rng(np.random.SeedSequence([NOISE_SEED, rep]))
        rng.standard_normal((P, K))  # Coordinate perturbations precede rotations.
        yield "diffuse", rotated_basis(v, rng.standard_normal((P, K)), BASE_TOL / np.sqrt(K * P))[0]
    rng = np.random.default_rng(np.random.SeedSequence([seed, rep]))
    selected = rng.permutation(P)[:K]
    d = np.zeros((P, K))
    d[selected, np.arange(K)] = 1.
    yield "concentrated", rotated_basis(v, d, BASE_TOL / np.sqrt(K * P))[0]


def experiment(x, loadings, start, rep, strength, cohort, direction_seed):
    sample = x.T @ x / (T - 1)
    truth = (loadings * FACTOR_VARIANCES) @ loadings.T + POPULATION_RESIDUAL
    whiten = solve_triangular(cholesky(truth, lower=True), ID, lower=True)
    values, v = leading_eigenpairs(sample)  # Ascending retained eigenvalues.
    exact = (v * values) @ v.T
    base, reference, _ = assemble(sample, exact, CUTOFF)
    base_loss = covariance_loss(base, truth, whiten)
    ratio = eigvalsh(sample, subset_by_index=(P-K-1, P-K-1))[0] / values[0]
    left = x @ v / np.sqrt((T - 1) * values)
    vmax = np.max(sample.diagonal())

    def compare(w, shape, updates):
        error = np.linalg.norm(w - v @ (v.T @ w), 2)
        tangent = error / np.linalg.svd(v.T @ w, compute_uv=False)[-1]
        ls, q = score_fit(x, w)
        # Isometry between range(S) and the left singular space of X.
        sine = np.linalg.norm(q - left @ (left.T @ q), 2)
        z = np.sqrt(ratio) * tangent
        bound = vmax * z / np.hypot(1., z)
        assert np.max(np.abs(ls - exact)) <= vmax * sine + 5e-10
        assert vmax * sine <= bound + 5e-10
        # The coordinate experiment uses the sample eigenvalues, as in the
        # original stress test. The projector and block cases use compression.
        if shape in ("gaussian", "signs"):
            direct = (w * values) @ w.T
        else:
            direct = direct_fit(sample, w)
        fits = [("direct", direct), ("least_squares", ls)]
        if shape in ("diffuse", "concentrated"):
            w1 = np.linalg.qr(sample @ w)[0]
            fits.append(("one_more_update", direct_fit(sample, w1)))
        for method, common in fits:
            estimate, used, clipped = assemble(sample, common, CUTOFF)
            loss = covariance_loss(estimate, truth, whiten)
            changed = np.count_nonzero(np.triu((used != 0) != (reference != 0), 1))
            # The same strict test is implemented with shifted Cholesky for
            # block iterations, where the actual minimum is not reported.
            minimum = raw_min = negatives = ""
            if shape == "block":
                try:
                    cholesky(estimate - PD_TOL*ID, lower=True, check_finite=False)
                    passed = 1
                except np.linalg.LinAlgError:
                    passed = 0
            else:
                minimum = eigvalsh(estimate, subset_by_index=(0, 0))[0]
                passed = int(minimum > PD_TOL)
                spectrum = eigvalsh(sample - common)
                raw_min = spectrum[0]
                negatives = np.count_nonzero(spectrum < -PD_TOL)
                if method == "least_squares":
                    assert negatives == 0
            refit = method == "least_squares"
            yield dict(cohort=cohort, strength=strength, rep=rep, shape=shape,
                       updates=updates, method=method, projector_error=error,
                       boundary_ratio=ratio, tan_theta=tangent,
                       sin_phi=sine if refit else "", sample_max_variance=vmax,
                       bound_in_b=bound / BASE_TOL if refit else "",
                       entry_in_b=np.max(np.abs(common - exact)) / BASE_TOL,
                       clipped_scales=clipped, eligible=passed, minimum_eigenvalue=minimum,
                       raw_minimum_eigenvalue=raw_min, raw_negative_eigenvalues=negatives,
                       changed_unordered_pairs=changed, loss=loss, exact_loss=base_loss,
                       excess_loss_pct=100 * (loss / base_loss - 1))

    if start is not None:
        w = start
        for m in range(4):
            yield from compare(w, "block", m)
            if m < 3:
                w = np.linalg.qr(x.T @ (x @ w) / (T - 1))[0]
    if strength == 1:
        for shape, w in rotations(v, rep, direction_seed, start is not None):
            yield from compare(w, shape, "")
        if start is not None:
            sign_seed = DIRECTION_SEEDS["selection"][1]
            rng = np.random.default_rng(np.random.SeedSequence([NOISE_SEED, rep]))
            gaussian = rng.standard_normal((P, K))
            rng = np.random.default_rng(np.random.SeedSequence([sign_seed, rep]))
            signs = rng.choice([-1., 1.], size=(P, K))
            for shape, direction in (("gaussian", gaussian), ("signs", signs)):
                w, _ = coordinate_readout(v, direction, BASE_TOL / np.sqrt(P))
                yield from compare(w, shape, "")


def generate():
    for strength, seed in zip(STRENGTHS, SEEDS["bounded"]):
        rng = np.random.default_rng(seed)
        for rep in range(1, REPLICATIONS + 1):
            x, loadings = panel(rng, "bounded", strength)
            start = np.linalg.qr(rng.standard_normal((P, K)))[0]
            yield from experiment(x, loadings, start, rep, strength, "archived_selection",
                                  DIRECTION_SEEDS["selection"][0])
    fresh = next(c for c in FRESH_COHORTS if c.name == "fresh_100")
    rng = np.random.default_rng(fresh.seed)
    for rep in range(1, fresh.panels + 1):
        x, loadings = panel(rng, "bounded", 1.)
        yield from experiment(x, loadings, None, rep, 1., fresh.name, fresh.direction_seed)


KEYS = ("cohort", "strength", "shape", "updates", "method")


def summarise(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in KEYS)].append(row)
    for key, group in groups.items():
        assert sorted(int(r["rep"]) for r in group) == list(range(1, 101))
        def med(field):
            return median(float(r[field]) for r in group)
        yield dict(zip(KEYS, key), panels=len(group), eligible=sum(int(r["eligible"]) for r in group),
                   entry_target=sum(float(r["entry_in_b"]) <= 1 for r in group),
                   median_entry_in_b=med("entry_in_b"), median_excess_loss_pct=med("excess_loss_pct"),
                   median_changed_pairs=med("changed_unordered_pairs"),
                   same_support=sum(int(r["changed_unordered_pairs"]) == 0 for r in group),
                   median_boundary_ratio=med("boundary_ratio"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent)
    out = parser.parse_args().out
    out.mkdir(exist_ok=True, parents=True)
    panels = list(generate())
    summary = list(summarise(panels))
    assert len(panels) == 3700 and len(summary) == 37
    write_csv(out / "refit_panels.csv", panels)
    write_csv(out / "refit_summary.csv", summary)
    print(f"Refit comparisons on {len(panels)} panel-method records in {len(summary)} groups.")
