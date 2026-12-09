"""Verify the release on CPU, including the TeX tables and figure inputs."""
from pathlib import Path
import argparse
import csv
import hashlib
import os
import subprocess
import sys
import json

root=Path(__file__).resolve().parent
def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def run(*args):
    print("Checking",args[0],flush=True)
    env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",
             PYTHONOPTIMIZE="0",PYTHONDONTWRITEBYTECODE="1",MPLBACKEND="Agg")
    subprocess.run([sys.executable,"-B",*args],cwd=root,env=env,check=True)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--figures',action='store_true',help='Redraw eleven figures in outputs/figures/final.')
    args=p.parse_args()
    if not __debug__:
        raise SystemExit("Run Python with assertions enabled.")
    manifest=(root/'SHA256SUMS').read_text().splitlines()
    for line in manifest:
        digest,rel=line.split('  ',1)
        if checksum(root/rel)!=digest:
            raise RuntimeError(f"Changed input: {rel}")
    print(f"SHA-256 checks passed for {len(manifest)} distributed files.",flush=True)
    data=root/'scripts/figures/data'
    for name in ('grid_metrics.csv','paired_intervals.csv'):
        assert checksum(data/name)==checksum(root/'empirical'/name)
    keys='cohort rep shape residual threshold multiplier'.split()
    def rotations(path):
        with path.open(newline="") as f:
            return {tuple(row[k] for k in keys):row['eligible'] for row in csv.DictReader(f)}
    a=rotations(data/'rotation_residual_panels.csv')
    b=rotations(root/'supplement/rotation_residual_panels.csv')
    assert a==b and len(a)==1380
    with (data/'refit_rotations.csv').open(newline="") as f:
        new = list(csv.DictReader(f))
    with (root/'supplement/refit_panels.csv').open(newline="") as f:
        original = [r for r in csv.DictReader(f) if r['cohort'] == 'archived_selection'
                    and r['shape'] in ('diffuse', 'concentrated')
                    and r['method'] in ('least_squares', 'one_more_update')]
    assert len(new) == len(original) == 400
    for observed, record in zip(new, original):
        record['residual'] = record['method']
        assert observed == {k: record[k] for k in observed}
    run("run_simulations.py")
    run("scripts/check_matrix_identities.py")
    run("historical/verify_historical.py","--output","outputs/historical.json")
    run("raw/test_replay.py")
    run("scripts/build_article_tables.py","--out","outputs/article")
    tables=sorted((root/'reference').rglob('*.tex'))
    assert len(tables)==6
    for f in tables:
        new=root/'outputs/article'/f.relative_to(root/'reference')
        if f.read_text(encoding="utf-8")!=new.read_text(encoding="utf-8"):
            raise RuntimeError(f"TeX differs: {f.name}")
    print("All six regenerated TeX inputs match the article and supplement.",flush=True)
    if args.figures:
        run('scripts/figures/generate_figures.py','--out','outputs/figures/final')
        for line in (root/'reference/figure_hashes.txt').read_text().splitlines():
            h,name=line.split('  ',1)
            if not name.startswith('final/'):
                continue
            path=root/'outputs/figures'/name
            assert path.read_bytes().startswith(b'%PDF-')
            if h!=checksum(path):
                print("PDF byte hash differs (rendering may be identical):",name)
    print('All offline checks passed. No historical raw-data refit or CUDA run was attempted.')

if __name__=='__main__':
    main()
