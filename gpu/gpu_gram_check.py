"""Check CUDA covariance products for the archived factor-panel design."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "supplement"))
from factor_iteration import K, P, REPLICATIONS, SEEDS, T, panel
from validate_tolerances import PANEL_SEED


def check():
    import cupy as cp

    properties = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)
    device_name = properties["name"]
    if isinstance(device_name, bytes):
        device_name = device_name.decode()
    result = {
        "device": device_name,
        "precision": "float64",
        "cupy": cp.__version__,
        "numpy": np.__version__,
        "cuda_driver_api_version": cp.cuda.runtime.driverGetVersion(),
        "max_tolerance": {"rtol": 2e-12, "atol": 2e-12},
        "cohorts": {},
    }
    for cohort, seed in (("selection", SEEDS["bounded"][0]), ("validation", PANEL_SEED)):
        rng = np.random.default_rng(seed)
        worst = 0.0
        for start in range(0, REPLICATIONS, 12):
            rows = []
            for _ in range(start, min(start + 12, REPLICATIONS)):
                x, _ = panel(rng, "bounded", 1.0)
                if cohort == "selection":
                    rng.standard_normal((P, K))
                rows.append(x)
            host = np.stack(rows)
            device = cp.asarray(host)
            observed = cp.asnumpy((device.transpose(0, 2, 1) @ device) / (T - 1))
            expected = (host.transpose(0, 2, 1) @ host) / (T - 1)
            np.testing.assert_allclose(observed, expected, rtol=2e-12, atol=2e-12)
            worst = max(worst, float(np.max(np.abs(observed - expected))))
        result["cohorts"][cohort] = {
            "panels": REPLICATIONS, "seed": seed, "max_absolute_entry_error": worst,
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path(__file__).with_name("gpu_gram_check.json"))
    args = parser.parse_args()
    args.out.write_text(json.dumps(check(), indent=2) + "\n")
    print(args.out.read_text())
