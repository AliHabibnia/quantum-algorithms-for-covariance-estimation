"""Numerical checks of the inequalities and the archived portfolio comparisons.

Run from the project root with the single-threaded BLAS settings in SIMULATIONS.md.
The scikit-learn reference is used only here. The script writes verification.json
after every check passes. Finite cases complement the algebraic proofs.
"""
import csv
import json
import math
import platform
from pathlib import Path

import numpy as np
import scipy
from scipy.linalg import eigvalsh
from sklearn import __version__ as sklearn_version
from sklearn.covariance import ledoit_wolf

from factor_iteration import BASE_TOL, K, P, REPLICATIONS, SEEDS, STRENGTHS, T, panel


HERE = Path(__file__).resolve().parent
CHECK_SEED = 706421
ROUND_OFF = 2e-11


def check_bound(observed, upper):
    if not (np.isfinite(observed) and observed <= upper + ROUND_OFF * (1 + upper)):
        raise AssertionError(f"Observed {observed} exceeds bound {upper}")


def spectral_checks(rng):
    """Check the weighted projector and compression bounds with real and complex bases."""
    for complex_case in (False, True):
        for trial in range(30):
            p, k = 12 + trial % 7, 1 + trial % 4
            eigenvectors = np.linalg.qr(rng.normal(size=(p, p)))[0]
            values = np.linspace(3, .2, p)
            S = (eigenvectors * values) @ eigenvectors.T
            V = eigenvectors[:, :k]
            common = (V * values[:k]) @ V.T
            noise = rng.normal(size=(p, k))
            if complex_case:
                noise = noise + 1j * rng.normal(size=(p, k))
            W = np.linalg.qr(V + 0.03 * noise)[0]
            approx_projector = W @ W.conj().T
            diff = approx_projector - V @ V.T
            row_error = np.linalg.norm(diff, axis=1).max()
            leverage = np.linalg.norm(V, axis=1).max()
            compressed = W.conj().T @ S @ W
            reconstructed = W @ compressed @ W.conj().T
            for tolerance in (row_error, np.linalg.norm(diff, 2)):
                upper = values[0] * tolerance * min(2, 2 * leverage + tolerance)
                check_bound(np.max(abs(reconstructed - common)), upper)
                check_bound(np.max(abs(reconstructed.real - common)), upper)

            noise = rng.normal(size=(k, k))
            if complex_case:
                noise = noise + 1j * rng.normal(size=(k, k))
            error = 0.02 * (noise + noise.conj().T)
            compressed_approx = W @ (compressed + error) @ W.conj().T
            upper = np.max(np.linalg.norm(W, axis=1))**2 * np.linalg.norm(error, 2)
            check_bound(np.max(abs(compressed_approx - reconstructed)), upper)

            if not complex_case:
                coord_error = np.max(abs(W * np.sign(np.sum(W * V, axis=0)) - V))
                vals = values[:k]
                noisy_values = vals * rng.uniform(0.97, 1.04, size=k)
                rel_error = np.max(abs(noisy_values / vals - 1))
                axis_max = np.max(abs(V), axis=0)
                rhs = vals @ ((1 + rel_error) * coord_error * (2 * axis_max + coord_error)
                              + rel_error * axis_max**2)
                check_bound(np.max(abs((W * noisy_values) @ W.T - common)), rhs)
    return {"real_projector_and_compression": 30, "complex_projector_and_compression": 30,
            "real_signed_eigenpair": 30}


def threshold_checks(rng):
    """Check spectral and inverse bounds with heterogeneous correlation thresholds."""
    for trial in range(30):
        p = 9 + trial % 8
        true = np.diag(rng.uniform(.9, 1.1, size=p))
        adjacent = np.arange(p - 1)
        true[adjacent, adjacent + 1] = rng.uniform(-.04, .04, size=p - 1)
        true[adjacent + 1, adjacent] = true[adjacent, adjacent + 1]
        noise = rng.uniform(-.003, .003, size=(p, p))
        pilot = true + (noise + noise.T) / 2
        sd = np.sqrt(np.diag(pilot))
        thresholds = 0.012 * np.outer(sd, sd)
        selected = np.where(abs(pilot) >= thresholds, pilot, 0)
        np.fill_diagonal(selected, np.diag(pilot))
        g = np.max(abs(pilot - true))
        assert g <= thresholds.min() / 2
        d_min = eigvalsh(true)[0]
        error = np.linalg.norm(selected - true, 2)
        inverse_error = np.linalg.norm(np.linalg.inv(selected) - np.linalg.inv(true), 2)
        for q in (0, 0.5):
            sparsity = np.count_nonzero(true, axis=1) if q == 0 else (abs(true)**q).sum(axis=1)
            upper = max(sparsity) * (thresholds.max() + g)**(1 - q) + g
            check_bound(error, upper)
            assert upper < d_min
            check_bound(inverse_error, upper / (d_min * (d_min - upper)))
    return {"residual_matrices": 30, "sparsity_exponents": [0, 0.5],
            "spectral_and_inverse_checks": 60}


def read_csv(filename):
    with (HERE / filename).open(newline="") as stream:
        return list(csv.DictReader(stream))


def check_panels():
    """Compare direct eigenvalue tests and external shrinkage fits with the archived outputs."""
    comparison = {(float(r["strength"]), int(r["rep"])): r
                  for r in read_csv("portfolio_comparison_panels.csv")}
    summaries = {float(r["strength"]): r for r in read_csv("portfolio_comparison_summary.csv")}
    assert len(comparison) == len(STRENGTHS) * REPLICATIONS
    max_intensity_error = 0.0
    eligible_counts = {}
    ranks = {}
    for strength, seed in zip(STRENGTHS, SEEDS["bounded"]):
        rng = np.random.default_rng(seed)
        eligible_counts[str(strength)] = {"3": 0, "6": 0}
        paired = []
        for rep in range(1, REPLICATIONS + 1):
            ref = comparison[strength, rep]
            x, _ = panel(rng, "bounded", strength)
            basis = np.linalg.qr(rng.standard_normal((P, K)))[0]
            sample = x.T @ x / (T - 1)
            _, intensity = ledoit_wolf(x, assume_centered=True)
            delta = abs(intensity - float(ref["lw_intensity"]))
            max_intensity_error = max(max_intensity_error, delta)
            check_bound(delta, 0)
            for step in range(1, 7):
                basis = np.linalg.qr(x.T @ (x @ basis))[0]
                if step not in (3, 6):
                    continue
                scores = x @ basis
                common = basis @ (scores.T @ scores / (T - 1)) @ basis.T
                raw = sample - common
                sd = np.sqrt(np.maximum(np.diag(raw), 1e-12))
                cutoff = (BASE_TOL + P**-.5) * np.outer(sd, sd)
                residual = np.where(abs(raw) >= cutoff, raw, 0)
                np.fill_diagonal(residual, np.diag(raw))
                lam = eigvalsh(common + residual, subset_by_index=(0, 0))[0]
                passed = lam > 1e-8
                if passed != bool(int(ref[f"pd_{step}"])):
                    raise AssertionError(f"Eligibility mismatch, strength={strength}, rep={rep}, step={step}")
                eligible_counts[str(strength)][str(step)] += int(passed)
                if step == 3 and passed:
                    paired.append(100 * (float(ref["risk_three"]) / float(ref["risk_exact"]) - 1))
        n = len(paired)
        rank = max(j for j in range(1, n // 2 + 1)
                   if 2 * sum(math.comb(n, i) for i in range(j)) <= 0.05 * 2**n)
        paired.sort()
        expected = [np.median(paired), paired[rank - 1], paired[n - rank]]
        cols = ("paired_risk_excess_pct", "paired_risk_ci_lo_pct", "paired_risk_ci_hi_pct")
        np.testing.assert_allclose(expected, [float(summaries[strength][key]) for key in cols],
                                   atol=ROUND_OFF, rtol=0)
        ranks[str(strength)] = [rank, n + 1 - rank]
    return {"panels": len(comparison), "eigenvalue_checks": 2 * len(comparison),
            "eligibility_cutoff": 1e-8, "positive_definite_at_updates": eligible_counts,
            "max_abs_shrinkage_intensity_difference": max_intensity_error,
            "paired_median_interval_order_statistics": ranks}


def main():
    rng = np.random.default_rng(CHECK_SEED)
    record = {
        "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
        "scikit_learn": sklearn_version, "finite_case_seed": CHECK_SEED,
        "panel_seeds": list(SEEDS["bounded"]), "inequality_roundoff_tolerance": ROUND_OFF,
        "spectral_checks": spectral_checks(rng), "threshold_checks": threshold_checks(rng),
        "panel_checks": check_panels(),
    }
    (HERE / "verification.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
