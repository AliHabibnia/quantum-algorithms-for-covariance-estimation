# Quantum Algorithms for High-Dimensional Covariance Matrix Estimation

Replication materials for *Quantum Algorithms for High-Dimensional Covariance Matrix Estimation: Statistical Accuracy and Computational Cost* by Ali Habibnia and Houman Kazemzadeh.

## Run the verification

Extract the [replication ZIP](Quantum_Covariance_Replication_Package.zip), then run the commands below from the extracted directory. The archive contains the inputs and reference outputs used by the verifier. The repository also provides the scripts and documentation for browsing.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python verify.py --figures
```

On Windows, create the environment with `py -3.12 -m venv .venv` and activate it in PowerShell with `.\.venv\Scripts\Activate.ps1`.

The verifier checks file hashes, runs the simulation checks, replays the archived historical results, and compares six regenerated LaTeX inputs with their reference copies. The `--figures` option also redraws eleven figures. Results are written to `outputs/`. The checks run offline on a CPU after installation. The article’s quantum cost comparisons use published bounds. Python dependencies are pinned in the requirements files.

## Where to find the code

| Location | Contents |
| --- | --- |
| [`SIMULATIONS.md`](SIMULATIONS.md) | Experiment map, seeds, and commands for rebuilding the simulations |
| [`supplement/`](supplement/) | Simulation and diagnostic scripts |
| [`historical/`](historical/README.md) | Historical portfolio verification and coverage |
| [`empirical/`](empirical/) | Historical estimates, paired comparisons, and the source data manifest |
| [`scripts/figures/`](scripts/figures/README.md) | Figure scripts and plotting instructions |
| [`tables/`](tables/) and [`reference/`](reference/) | Generated LaTeX tables and reference files used by the verifier |

For a full simulation rebuild, run `python run_simulations.py --rebuild simulation-rebuild` and use a new output directory. The [simulation guide](SIMULATIONS.md) describes the individual experiments. For just the six LaTeX inputs checked by the verifier, run `python scripts/build_article_tables.py --out outputs/article`.

## Historical data

The historical replay uses 26 daily strategy paths across the US 375 and Global 500 panels. Fourteen correspond to rows in the 190-setting grid. The replay recomputes all 224 paired point contrasts and the 12 bootstrap intervals for which both daily paths are available. The other 212 intervals are archived estimates. See the [historical verification notes](historical/README.md) for definitions and tolerances.

The underlying returns come from the Kenneth French Data Library. The [source data manifest](empirical/vintage_manifest.json) records the download URLs, release identifiers, and SHA-256 checksums for the files used. The package contains derived results. Re-estimation requires obtaining the original source files separately. The [historical refit notes](raw/README.md) describe the independent implementation and the scope of its verification.

## Citation and licence

Cite the article using the author and title details in [`CITATION.cff`](CITATION.cff). The code is distributed under the [MIT License](LICENSE-code.txt). Source data remain subject to the provider’s terms.
