"""Check archived simulations, or regenerate all outputs in a new directory."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
STEPS = (
    "factor_iteration", "portfolio_iteration", "portfolio_tables",
    "portfolio_comparison", "conditioning_illustration", "decision_accuracy",
    "validate_tolerances", "nonlinear_shrinkage", "paired_contrasts",
    "allocation_design", "residual_diagnostics", "perturbation_shapes",
    "rotation_rows", "rotation_residuals", "calibration_diagnostics", "refit",
)
CHECKS = ("verify_diagnostics", "verify_consolidated", "verify_nonlinear", "verify_results")


def execute(root, steps):
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               PYTHONDONTWRITEBYTECODE="1", PYTHONOPTIMIZE="0")
    for step in steps:
        start = time.monotonic()
        print(f"Running {step}", flush=True)
        subprocess.run([sys.executable, str(root / "supplement" / (step + ".py"))],
                       cwd=root, env=env, check=True)
        print(f"Completed {step} in {time.monotonic() - start:.1f} s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", metavar="DESTINATION", type=Path,
                        help="Regenerate all simulations in a new directory, then run checks.")
    args = parser.parse_args()
    if args.rebuild:
        root = args.rebuild.resolve()
        if root.exists():
            parser.error("Choose a new directory so existing results remain intact.")
        root.mkdir(parents=True)
        for folder in ("supplement", "tables", "figures"):
            (root / folder).mkdir()
        for script in (HERE / "supplement").glob("*.py"):
            shutil.copy2(script, root / "supplement" / script.name)
        execute(root, STEPS + CHECKS)
    else:
        # One verification script writes a JSON file. Isolate it in a temporary copy.
        import tempfile
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            for folder in ("supplement", "tables"):
                shutil.copytree(HERE / folder, root / folder)
            execute(root, CHECKS)


if __name__ == "__main__":
    main()
