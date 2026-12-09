"""Verify the singular-case eigenvalue corrections by numerical quadrature on a full panel."""
import numpy as np
from scipy.integrate import quad
from scipy.linalg import eigh

from factor_iteration import SEEDS, panel
from nonlinear_shrinkage import EDGE, analytical


def verify():
    x, _ = panel(np.random.default_rng(SEEDS["bounded"][0]), "bounded", 1)
    degrees = len(x) - 1
    sample = x.T @ x / degrees
    spectrum, vectors = eigh(sample)
    positive = spectrum[-degrees:]
    widths = degrees ** (-1 / 3) * positive
    offsets = (positive[:, None] - positive) / widths
    density = np.mean(np.maximum(0, 1 - offsets**2 / 5) * .75 / EDGE / widths, axis=1)

    def kernel(value):
        return .75 / EDGE * max(0., 1 - value**2 / 5)

    transform = []
    for offsets_at_eigenvalue in offsets:
        integrals = [quad(kernel, -EDGE, EDGE, weight="cauchy", wvar=t)[0] / (np.pi * width)
                     for t, width in zip(offsets_at_eigenvalue, widths)]
        transform.append(np.mean(integrals))
    transform_at_zero = quad(lambda t: kernel(t) * np.mean(1 / (positive + t * widths)), -EDGE, EDGE)[0] / np.pi
    corrected = 1 / (np.pi**2 * positive * (density**2 + np.square(transform)))
    nullity = len(sample) - degrees
    null_value = degrees / (nullity * np.pi * transform_at_zero)
    ref = (vectors * np.r_[np.full(nullity, null_value), corrected]) @ vectors.T
    actual = analytical(sample, degrees)
    relative_error = np.linalg.norm(ref - actual, "fro") / np.linalg.norm(ref, "fro")
    assert relative_error < 1e-8, relative_error
    print(f"Nonlinear shrinkage, relative Frobenius discrepancy: {relative_error:.3g}")


if __name__ == "__main__":
    verify()
