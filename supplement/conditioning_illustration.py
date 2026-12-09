"""Reproduce the deterministic illustrations, counts and checks; no quantum simulation.

Run from any directory: python3 supplement/conditioning_illustration.py
Outputs are written relative to this source file, not the current directory.
"""
from math import ceil, comb, log, pi, sqrt
from pathlib import Path
import csv
import json
import platform
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
for name in ("figures", "tables"):
    (ROOT / name).mkdir(exist_ok=True)


def gmv(A):
    z = np.linalg.solve(A, np.ones(len(A)))
    return z / z.sum()


def acceptance(A):
    # Ideal reciprocal rotation at c = lambda_min(A), h = ones / sqrt(len).
    h = np.ones(len(A)) / sqrt(len(A))
    return np.linalg.eigvalsh(A)[0] ** 2 * np.linalg.norm(np.linalg.solve(A, h)) ** 2


def diagnostics(alpha):
    # S has unit variances and correlation 0.9; eigenvalues 1.9 and 0.1.
    S = np.array([[1., 0.9], [0.9, 1.]])
    A = (1 - alpha) * S + alpha * np.eye(2)
    lower, upper = np.linalg.eigvalsh(A)
    w = gmv(A)
    return lower, upper, upper / lower, acceptance(A), w[0], w[1], w @ A @ w, w @ S @ w


def allocation(alpha):
    # S = diag(1, 4) shrunk towards (trace(S)/2) I; S is also the reference
    # covariance under which the variance of the chosen weights is evaluated.
    S = np.diag([1., 4.])
    A = (1 - alpha) * S + alpha * (np.trace(S) / 2) * np.eye(2)
    eig = np.linalg.eigvalsh(A)
    w = gmv(A)
    return eig[-1] / eig[0], acceptance(A), w[0], w[1], w @ A @ w, w @ S @ w


def hoeffding_draws(bound, eps, delta):
    return ceil(2 * bound ** 2 * log(2 / delta) / eps ** 2)


def amplitude_parameter(tol, amplitude=0.5):
    # Smallest N with 2 pi sqrt(a(1-a))/N + pi^2/N^2 <= tol (Brassard et al., Thm 12, k=1).
    n = 1
    while 2 * pi * sqrt(amplitude * (1 - amplitude)) / n + pi ** 2 / n ** 2 > tol:
        n += 1
    return n


def majority_success(runs, success=8 / pi ** 2):
    # Probability that more than half of the runs succeed.
    return sum(comb(runs, j) * success ** j * (1 - success) ** (runs - j)
               for j in range(runs // 2 + 1, runs + 1))


def median_runs(delta):
    r = 1
    while 1 - majority_success(r) > delta:
        r += 2
    return r


def cosine_basis(p):
    # Orthonormal DCT-II basis; every column has entries of order p^(-1/2).
    i, j = np.arange(p)[:, None], np.arange(p)[None, :]
    Q = sqrt(2 / p) * np.cos(pi * (i + 0.5) * j / p)
    Q[:, 0] /= sqrt(2)
    return Q


# ---------------------------------------------------------------------------
# Shrinkage examples
# ---------------------------------------------------------------------------
grid = np.linspace(0., 1., 201)
equal = np.array([diagnostics(a) for a in grid])
unequal = np.array([allocation(a) for a in grid])

assert np.allclose(equal[:, 4:6], 0.5, atol=1e-13)
assert np.allclose(equal[:, 3], 1. / equal[:, 2] ** 2, atol=1e-13)
assert np.allclose(equal[:, 6], 0.95 - 0.45 * grid, atol=1e-13)
assert np.allclose(equal[:, 7], 0.95, atol=1e-13)
assert np.allclose(diagnostics(0.)[:4], (0.1, 1.9, 19., 1. / 361.))
assert np.allclose(diagnostics(0.5)[:4], (0.55, 1.45, 29. / 11., 121. / 841.))

# Right-hand side in the smallest-eigenvalue eigenspace: acceptance equals one.
for a in grid:
    A = np.array([[1., 0.9 * (1 - a)], [0.9 * (1 - a), 1.]])
    h = np.array([1., -1.]) / sqrt(2.)
    assert abs((0.1 + 0.9 * a) ** 2 * np.linalg.norm(np.linalg.solve(A, h)) ** 2 - 1.) < 1e-12

assert np.allclose(allocation(0.), (4., 17. / 32., 0.8, 0.2, 0.8, 0.8))
assert np.allclose(allocation(0.5)[2:], (0.65, 0.35, 1.1375, 0.9125))
assert np.allclose(allocation(1.), (1., 1., 0.5, 0.5, 1.25, 1.25))
assert np.allclose(unequal[:, 4], 0.8 + 0.9 * grid - 0.45 * grid ** 2)
assert np.allclose(unequal[:, 5], 0.8 + 0.45 * grid ** 2)

# ---------------------------------------------------------------------------
# Counts quoted in the text
# ---------------------------------------------------------------------------
# Single entry: T=4096, B=1, eps=0.01, delta=0.05.
draws = hoeffding_draws(1., 0.01, 0.05)
per_run = amplitude_parameter(0.01 / 2.)
runs = median_runs(0.05)
assert (draws, per_run, runs, per_run * runs) == (73778, 632, 7, 4424)
assert majority_success(7) > 0.972 and majority_success(5) < 0.95
assert abs(0.01 / 400 - 2.5e-5) < 1e-18

# Sensitivity of the same T=252 variance target to the marked-state overlap.
T, overlap = 252, 0.3
portfolio_run = amplitude_parameter(sqrt(2. / (T - 1)) * overlap, overlap)
small_overlap = 1 / 500
small_overlap_run = amplitude_parameter(sqrt(2. / (T - 1)) * small_overlap, small_overlap)
assert portfolio_run == 111 and portfolio_run * runs == 777
assert small_overlap_run == 1607 and small_overlap_run * runs == 11249

# Tolerances for p=500, T=252 and the two-by-two rotation example.
b = sqrt(log(500) / 252)
vector_tolerance = b / sqrt(500)
bellante_per_vector = 1 / vector_tolerance ** 2
tomography_per_vector = min(bellante_per_vector, sqrt(500) / vector_tolerance)
assert np.isclose(tomography_per_vector, 500 / b)
assert (round(tomography_per_vector), round(bellante_per_vector)) == (3184, 20275)
assert round(b, 3) == 0.157 and round(b / sqrt(500), 4) == 0.0070
assert round(b / sqrt(2 * 500), 4) == 0.0050
c = 1 / sqrt(2.)
rotated = np.array([[c, -c], [c, c]]) @ np.diag([2., 1.]) @ np.array([[c, c], [-c, c]])
assert np.allclose(rotated, [[1.5, 0.5], [0.5, 1.5]])

# Three-series example: equal spectra and leading vector, different averages.
avg = np.array([0., 0.5, 0.5])
for sign, target in ((1., 0.75), (-1., 0.25)):
    M = np.array([[3., 0., 0.], [0., 1., sign * 0.5], [0., sign * 0.5, 1.]])
    vals, vecs = np.linalg.eigh(M)
    assert np.allclose(vals, (0.5, 1.5, 3.)) and np.allclose(np.abs(vecs[:, -1]), (1., 0., 0.))
    assert abs(avg @ M @ avg - target) < 1e-14


# ---------------------------------------------------------------------------
# Deterministic inequalities evaluated on fixed inputs
# ---------------------------------------------------------------------------
def check_common_component():
    """Lemma 1, Lemma 2 and the compression bound."""
    cases = 0
    for p in (8, 16, 32):
        k = 3
        Q = cosine_basis(p)
        lam = np.concatenate([p * np.array([1., 0.6, 0.3]), np.linspace(1., 0.2, p - k)])
        S = (Q * lam) @ Q.T
        V, P = Q[:, :k], Q[:, :k] @ Q[:, :k].T
        C = (V * lam[:k]) @ V.T
        nu = np.linalg.norm(P, axis=0).max()
        for theta in (0.002, 0.02, 0.1, 0.4):
            W = np.cos(theta) * V + np.sin(theta) * Q[:, k:2 * k]
            assert np.allclose(W.T @ W, np.eye(k))

            # Lemma 1: signed eigenpairs with relative eigenvalue error e.
            signs = np.array([1., -1., 1.])
            rel = np.array([0.03, -0.03, 0.015])
            C_eig = (W * signs * lam[:k] * (1 + rel)) @ (W * signs).T
            d, e = np.abs(W - V).max(), np.abs(rel).max()
            vmax = np.abs(V).max(axis=0)
            bound = lam[:k] @ ((1 + e) * d * (2 * vmax + d) + e * vmax ** 2)
            assert np.abs(C_eig - C).max() <= bound + 1e-12

            # Lemma 2: projector route, and invariance to the choice of basis.
            Pt = W @ W.T
            eps = np.linalg.norm(Pt - P, 2)
            assert abs(eps - np.sin(theta)) < 1e-10
            G = W.T @ S @ W
            C_proj = W @ G @ W.T
            bound = np.linalg.norm(S, 2) * eps * min(2., 2 * nu + eps)
            assert np.abs(C_proj - C).max() <= bound + 1e-12
            rot, _ = np.linalg.qr(np.array([[2., 1., 0.], [1., 3., 1.], [0., 1., 4.]]))
            WR = W @ rot
            assert np.allclose(WR @ (WR.T @ S @ WR) @ WR.T, C_proj)

            # Compression: an operator-norm error u in the small matrix.
            D = np.array([[0.4, 0.1, 0.], [0.1, -0.3, 0.2], [0., 0.2, 0.1]])
            leverage = np.linalg.norm(W, axis=1).max()
            assert leverage <= nu + eps + 1e-12
            assert np.abs(W @ D @ W.T).max() <= leverage ** 2 * np.linalg.norm(D, 2) + 1e-12
            cases += 1
    return cases


def check_thresholding():
    """Proposition 1(b) and the inverse bound."""
    cases, inverse_cases = 0, 0
    p = 12
    i = np.arange(p)
    U = np.eye(p)
    U[i[:-1], i[:-1] + 1] = U[i[:-1] + 1, i[:-1]] = 0.3 * (-1.) ** i[:-1]
    U[i[:-2], i[:-2] + 2] = U[i[:-2] + 2, i[:-2]] = 0.05
    smallest = np.linalg.eigvalsh(U)[0]
    assert smallest > 0
    pattern = np.cos(i[:, None] + i[None, :])
    for t in (0.02, 0.06, 0.12, 0.3):
        R = U + (t / 2) * pattern
        kept = np.where(np.abs(R) >= t, R, 0.)
        np.fill_diagonal(kept, np.diag(R))
        error = np.linalg.norm(kept - U, 2)
        for q in (0., 0.25, 0.5, 0.75):
            weights = (U != 0).astype(float) if q == 0 else np.abs(U) ** q
            m = weights.sum(axis=1).max()
            h = m * (1.5 * t) ** (1 - q) + t / 2
            assert error <= h + 1e-12
            if h < smallest:
                gap = np.linalg.norm(np.linalg.inv(kept) - np.linalg.inv(U), 2)
                assert gap <= h / (smallest * (smallest - h)) + 1e-12
                inverse_cases += 1
            cases += 1
    assert inverse_cases > 0
    return cases


def check_correlation_thresholds():
    """Check Proposition 1(b) with heterogeneous diagonals and thresholds."""
    p = 12
    variances = np.linspace(0.65, 1.8, p)
    cov = np.diag(variances)
    off = 0.23 * np.sqrt(variances[:-1] * variances[1:])
    cov += np.diag(off, 1) + np.diag(off, -1)
    smallest = np.linalg.eigvalsh(cov)[0]
    indices = np.arange(p)
    pattern = np.cos(indices[:, None] + indices[None, :])
    cases, inverses = 0, 0
    for tau in (0.025, 0.10, 0.25):
        g = tau * variances.min() / 4
        pilot = cov + g * pattern
        sd = np.sqrt(pilot.diagonal())
        thresholds = tau * np.outer(sd, sd)
        lower = tau * (variances.min() - g)
        upper = tau * (variances.max() + g)
        assert 2*g <= lower and lower <= thresholds.min() and thresholds.max() <= upper
        kept = np.where(np.abs(pilot) >= thresholds, pilot, 0.)
        np.fill_diagonal(kept, pilot.diagonal())
        error = np.linalg.norm(kept - cov, 2)
        assert np.max(np.abs(kept - pilot)) <= upper
        for q in (0., 0.25, 0.5, 0.75):
            weights = cov != 0 if q == 0 else np.abs(cov)**q
            bound = weights.sum(axis=1).max() * (upper + g)**(1-q) + g
            assert error <= bound + 1e-12
            if bound < smallest:
                inverse_error = np.linalg.norm(np.linalg.inv(kept) - np.linalg.inv(cov), 2)
                assert inverse_error <= bound / (smallest * (smallest-bound)) + 1e-12
                inverses += 1
            cases += 1
    assert inverses > 0
    return {"spectral_cases": cases, "inverse_cases": inverses}


def check_block_iteration():
    """Projector error of subspace iteration against C0 * ratio**m."""
    p, k = 12, 2
    Q = cosine_basis(p)
    lam = np.array([8., 4., 2., 1.5, 1.2, 1., 0.8, 0.6, 0.5, 0.4, 0.3, 0.2])
    root = np.sqrt(lam)[:, None] * Q.T
    n = 2 * p - 1
    X = sqrt(n / 2) * np.vstack([root, -root])          # centred panel with X'X/n = S
    S = X.T @ X / n
    assert np.allclose(X.mean(axis=0), 0.) and np.allclose(S, (Q * lam) @ Q.T)
    V1, V2 = Q[:, :k], Q[:, k:]
    P = V1 @ V1.T
    W = (V1 + Q[:, k:2 * k]) / sqrt(2)                   # 45 degrees from the target
    C0 = np.linalg.norm((V2.T @ W) @ np.linalg.inv(V1.T @ W), 2)
    ratio = lam[k] / lam[k - 1]
    tolerance = sqrt(log(500) / 252) / sqrt(2 * 500)
    updates = ceil(log(C0 / tolerance) / log(1 / ratio))
    assert np.isclose(C0, 1.) and np.isclose(ratio, 0.5) and updates == 8
    for m in range(updates + 1):
        error = np.linalg.norm(W @ W.T - P, 2)
        assert error <= C0 * ratio ** m + 1e-12
        if m < updates:
            W, _ = np.linalg.qr(X.T @ (X @ W) / n)
    assert error <= tolerance
    return {"panel_rows": X.shape[0], "panel_columns": p, "rank": k,
            "tolerance_reference_rows": 252, "tolerance_reference_columns": 500,
            "starting_angle_tangent": float(C0), "eigenvalue_ratio": float(ratio),
            "projector_tolerance": tolerance, "updates": updates,
            "bound_after_updates": C0 * ratio ** updates, "error_after_updates": error}


def check_additional_bounds():
    """Fixed inputs for the row-norm refinement, Ritz lift, and risk examples."""
    dim = 40
    rotated = cosine_basis(dim)
    signal = rotated[:, :2]
    spectrum = np.ones(dim)
    spectrum[:2] = [40., 18.]
    covariance = (rotated * spectrum) @ rotated.T
    target = signal @ signal.T
    basis = signal * np.cos(.025) + rotated[:, 2:4] * np.sin(.025)
    projector = basis @ basis.T
    error = projector - target
    epsilon = np.linalg.norm(error, 2)
    row_error = np.linalg.norm(error, axis=1).max()
    leverage = np.linalg.norm(target, axis=1).max()
    common_error = np.abs(projector @ covariance @ projector - target @ covariance @ target).max()
    assert common_error <= spectrum[0] * row_error * min(2., 2 * leverage + row_error)

    compression = basis.T @ covariance @ basis
    perturbation = np.array([[0., .08], [.08, 0.]])
    eigenvalues, axes = np.linalg.eigh(compression + perturbation)
    recovered = basis @ axes[:, ::-1]
    recovered *= np.where(np.sum(recovered * signal, axis=0) < 0, -1, 1)
    weight_error = np.max(np.abs(eigenvalues[::-1] - spectrum[:2]))
    comp_error = np.linalg.norm(perturbation, 2)
    assert weight_error <= 2 * spectrum[0] * epsilon + comp_error
    internal_gap = min(spectrum[1], spectrum[0] - spectrum[1])
    small_gap = np.diff(np.linalg.eigvalsh(compression))[0]
    row_max = np.linalg.norm(basis, axis=1).max()
    vector_bound = 2**1.5 * (2 * spectrum[0] * epsilon / internal_gap + row_max * comp_error / small_gap)
    assert np.max(np.abs(recovered - signal)) <= vector_bound

    returns = np.zeros(252)
    returns[:2] = [1, -1]
    kurtosis = np.mean(returns**4) / np.mean(returns**2)**2
    assert np.isclose(kurtosis, len(returns) / 2)
    minus_case = amplitude_parameter(.1 * sqrt(2 / 251), .1)
    assert minus_case == 217
    return {"rowwise_bound_checked": True, "ritz_lift_checked": True,
            "sparse_return_kurtosis": float(kurtosis), "minus_example_calls": minus_case,
            "minus_example_amplified": 7 * minus_case}


checks = {
    "python": platform.python_version(),
    "numpy": np.__version__,
    "matplotlib": matplotlib.__version__,
    "single_entry": {"exact_scan": 4096, "hoeffding_draws": draws,
                     "amplitude_parameter": per_run, "runs": runs,
                     "evaluations": per_run * runs,
                     "success_seven_runs": majority_success(7),
                     "success_five_runs": majority_success(5)},
    "fixed_portfolio": {"relative_tolerance": sqrt(2. / (T - 1)), "overlap": overlap,
                        "amplitude_parameter": portfolio_run,
                        "evaluations": portfolio_run * runs,
                        "small_overlap": small_overlap, "small_overlap_per_run": small_overlap_run,
                        "small_overlap_evaluations": small_overlap_run * runs, "exact_inner_products": T},
    "tolerances_p500_T252": {"b": b, "eigenvector": b / sqrt(500),
                             "projector_k2": b / sqrt(2 * 500),
                             "tomography_factor_per_vector": tomography_per_vector,
                             "bellante_readout_factor_per_vector": bellante_per_vector},
    "half_shrinkage": {"equal_fitted": diagnostics(0.5)[6], "equal_reference": diagnostics(0.5)[7],
                       "unequal_weights": list(allocation(0.5)[2:4]),
                       "unequal_fitted": allocation(0.5)[4], "unequal_reference": allocation(0.5)[5]},
    "common_component_cases": check_common_component(),
    "thresholding_cases": check_thresholding(),
    "correlation_thresholding": check_correlation_thresholds(),
    "block_iteration": check_block_iteration(),
    "additional_bounds": check_additional_bounds(),
}
(ROOT / "supplement/checks.json").write_text(json.dumps(checks, indent=2) + "\n")

# ---------------------------------------------------------------------------
# Grid, tables and figure
# ---------------------------------------------------------------------------
with (ROOT / "supplement/conditioning_grid.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["alpha", "lambda_min", "lambda_max", "condition_number", "ideal_acceptance",
                     "weight_1", "weight_2", "fitted_variance", "reference_variance",
                     "unequal_condition_number", "unequal_acceptance", "unequal_weight_1",
                     "unequal_weight_2", "unequal_fitted_variance", "unequal_reference_variance"])
    writer.writerows((a, *row, *other) for a, row, other in zip(grid, equal, unequal))

levels = (0., 0.25, 0.5, 0.75, 1.)
lines = [r"\begin{tabular}{rrrrrrr}", r"\toprule",
         r"$\alpha$ & $\lambda_{\min}$ & $\lambda_{\max}$ & $\kappa(A_\alpha)$ & $P_{\mathrm{acc}}$ "
         r"& $w^\top A_\alpha w$ & $w^\top Sw$ \\",
         r"\midrule"]
for a in levels:
    lo, hi, kappa, prob, _, _, fitted, reference = diagnostics(a)
    lines.append(f"{a:.2f} & {lo:.3f} & {hi:.3f} & {kappa:.3f} & {prob:.5f} & {fitted:.4f} & {reference:.4f}"
                 + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
(ROOT / "tables/conditioning.tex").write_text("\n".join(lines) + "\n")

lines = [r"\begin{tabular}{rrrrrr}", r"\toprule",
         r"$\alpha$ & $\kappa(A_\alpha)$ & $P_{\mathrm{acc}}$ & $(w_1,w_2)$ & $w^\top A_\alpha w$ & $w^\top Sw$ \\",
         r"\midrule"]
for a in levels:
    kappa, prob, w1, w2, fitted, reference = allocation(a)
    lines.append(f"{a:.2f} & {kappa:.3f} & {prob:.5f} & $({w1:.3f},\\,{w2:.3f})$ & {fitted:.4f} & {reference:.4f}"
                 + r" \\")
lines += [r"\bottomrule", r"\end{tabular}"]
(ROOT / "tables/allocation.tex").write_text("\n".join(lines) + "\n")

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "pdf.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 3, figsize=(11.4, 3.0), constrained_layout=True)
axes[0].plot(grid, equal[:, 2], color="#195f7c", linewidth=2, label="equal variances")
axes[0].plot(grid, unequal[:, 0], color="#195f7c", linewidth=2, linestyle=":",
             label=r"$S=\mathrm{diag}(1,4)$")
axes[0].set(ylabel="Condition number", title="(a) Conditioning", yticks=[1, 5, 10, 15, 19])
axes[0].legend(frameon=False, loc="upper right")
panels = ((axes[1], "(b) Equal variances", equal[:, 6], equal[:, 7]),
          (axes[2], r"(c) $S=\mathrm{diag}(1,4)$", unequal[:, 4], unequal[:, 5]))
for ax, title, fitted, reference in panels:
    ax.plot(grid, fitted, color="#195f7c", linewidth=2, label=r"under fitted $A_\alpha$")
    ax.plot(grid, reference, color="#986432", linewidth=2, linestyle="--", label=r"under fixed $S$")
    ax.set(title=title, ylim=(0.42, 1.32), yticks=[0.5, 0.75, 1., 1.25])
axes[1].set_ylabel("Variance of selected weights")
axes[1].legend(frameon=False, loc="upper right")
for ax in axes:
    ax.set(xlabel=r"Shrinkage intensity $\alpha$", xlim=(0, 1))
    ax.grid(axis="y", color="#e3e6e8", linewidth=0.6)
fig.savefig(ROOT / "figures/conditioning.pdf", metadata={"CreationDate": None, "ModDate": None})
fig.savefig(ROOT / "figures/conditioning.png", dpi=180)
plt.close(fig)
print("Created CSV, JSON, LaTeX tables and figure; identities, counts and inequalities checked.")
