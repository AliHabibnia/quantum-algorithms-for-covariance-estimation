"""Verify the archived calculations and optionally redraw all article and supplement figures."""

import argparse
import csv
import hashlib
from math import isclose
import os
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "outputs"
PLOT_DATA = ROOT / "scripts" / "figures" / "data"


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(path):
    entries = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        if name in entries:
            raise ValueError(f"Duplicate entry in {path.name}: {name}")
        entries[name] = digest
    return entries


def run(script, *args):
    print("Checking", Path(script).name, flush=True)
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", PYTHONOPTIMIZE="0", PYTHONDONTWRITEBYTECODE="1",
               MPLBACKEND="Agg")
    subprocess.run([sys.executable, "-B", script, *args], cwd=ROOT, env=env, check=True)


def records(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check_inputs():
    entries = manifest(ROOT / "SHA256SUMS")
    if not entries:
        raise ValueError("The checksum manifest is empty.")
    for name, digest in entries.items():
        if checksum(ROOT / name) != digest:
            raise ValueError(f"Changed input: {name}")
    print(f"SHA-256 checks passed for {len(entries)} distributed files.", flush=True)

    # Check the figure inputs against the data used for tables and summary statistics.
    for name in ("grid_metrics.csv", "paired_intervals.csv"):
        if checksum(PLOT_DATA / name) != checksum(ROOT / "empirical" / name):
            raise ValueError(f"Figure input differs from the empirical results: {name}")
    keys = ("cohort", "rep", "shape", "residual", "threshold", "multiplier")

    def rotations(path):
        rows = records(path)
        index = {tuple(row[k] for k in keys): row for row in rows}
        if len(index) != len(rows) or len(index) != 1380:
            raise ValueError(f"Missing or duplicate rotation rows in {path}")
        return index

    plotted = rotations(PLOT_DATA / "rotation_residual_panels.csv")
    source = rotations(ROOT / "supplement" / "rotation_residual_panels.csv")
    if plotted.keys() != source.keys():
        raise ValueError("Rotation panel identifiers differ.")
    for key, row in plotted.items():
        original = source[key]
        if row["eligible"] != original["eligible"]:
            raise ValueError(f"Eligibility differs for {key}")
        for field in ("projector_error", "minimum_eigenvalue"):
            if not isclose(float(row[field]), float(original[field]), abs_tol=1e-12, rel_tol=0):
                raise ValueError(f"{field} differs for {key}")

    refits = records(PLOT_DATA / "refit_rotations.csv")
    original = [r for r in records(ROOT / "supplement" / "refit_panels.csv")
                if r["cohort"] == "archived_selection" and r["shape"] in ("diffuse", "concentrated")
                and r["method"] in ("least_squares", "one_more_update")]
    if len(refits) != 400 or len(original) != 400:
        raise ValueError("Expected 400 refit records for the rotation figure.")
    for observed, record in zip(refits, original):
        record["residual"] = record["method"]
        if observed != {k: record[k] for k in observed}:
            raise ValueError(f"Figure input differs from refit results at panel {record['rep']}")


def check_tables():
    with TemporaryDirectory() as tmp:
        stage = Path(tmp)
        run("scripts/build_article_tables.py", "--out", stage)
        reference = ROOT / "reference"
        files = sorted(path.relative_to(reference) for path in reference.rglob("*.tex"))
        if len(files) != 6 or set(files) != {path.relative_to(stage) for path in stage.rglob("*.tex")}:
            raise ValueError("Expected six LaTeX inputs matching the reference file list.")
        for name in files:
            if (reference / name).read_text(encoding="utf-8") != (stage / name).read_text(encoding="utf-8"):
                raise ValueError(f"LaTeX differs: {name}")
        shutil.copytree(stage, OUTPUT / "article", dirs_exist_ok=True)
    print("All six regenerated LaTeX inputs match the reference files.", flush=True)


def check_figures(strict):
    expected = manifest(ROOT / "reference" / "figure_hashes.txt")
    # Work in a fresh directory so a previous run cannot mask a missing figure.
    with TemporaryDirectory() as tmp:
        stage = Path(tmp)
        figures = stage / "figures"
        run("scripts/figures/generate_figures.py", "--out", figures / "final")
        run("supplement/factor_iteration.py", "--figure-only", figures / "factor_iteration.pdf")

        # The original conditioning experiment also writes tables and data beside its script.
        # Run an isolated copy to leave every archived file intact.
        script = stage / "supplement" / "conditioning_illustration.py"
        script.parent.mkdir()
        shutil.copy2(ROOT / "supplement" / script.name, script)
        run(script)
        for name in ("conditioning.tex", "allocation.tex"):
            if (stage / "tables" / name).read_text() != (ROOT / "tables" / name).read_text():
                raise ValueError(f"Conditioning example differs: {name}")

        produced = {p.relative_to(figures).as_posix() for p in figures.rglob("*.pdf")}
        if len(expected) != 13 or produced != expected.keys():
            raise ValueError(f"Unexpected figure set, differing files: {sorted(produced ^ expected.keys())}")
        differences = []
        for name, digest in expected.items():
            path = figures / name
            content = path.read_bytes()
            if not content.startswith(b"%PDF-") or not content.rstrip().endswith(b"%%EOF"):
                raise ValueError(f"Incomplete PDF: {name}")
            if checksum(path) != digest:
                differences.append(name)
            target = OUTPUT / "figures" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
    if differences:
        message = "PDF hashes differ from the reference files: " + ", ".join(differences)
        if strict:
            raise ValueError(message)
        print("Warning:", message, file=sys.stderr)
        print("Check the fonts and rendering environment before comparing the figures.", file=sys.stderr)
    else:
        print(f"All {len(expected)} PDF figures match the reference hashes.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--figures", action="store_true", help="Redraw all 13 PDFs in outputs/figures/.")
    parser.add_argument("--strict-figures", action="store_true",
                        help="Redraw all figures and fail if any PDF differs byte for byte.")
    args = parser.parse_args()
    if not __debug__:
        parser.error("Run Python with assertions enabled.")
    check_inputs()
    run("run_simulations.py")
    run("scripts/check_matrix_identities.py")
    run("historical/verify_historical.py", "--output", "outputs/historical.json")
    run("raw/test_replay.py")
    check_tables()
    if args.figures or args.strict_figures:
        check_figures(args.strict_figures)
    print("Numerical checks passed. Historical re-estimation and CUDA checks are separate.")


if __name__ == "__main__":
    main()
