# Quantum Algorithms for High-Dimensional Covariance Matrix Estimation

*Statistical Accuracy and Computational Cost*

Ali Habibnia and Houman Kazemzadeh

This repository contains the code and numerical results for the article and its technical supplement. The simulations examine how errors in factor estimates affect residual thresholding, positive definiteness, and portfolio risk. The US panel contains 375 portfolio return series. The global panel adds 125 international series. The quantum cost comparisons draw on published bounds. All replication steps below run on a CPU.

## Reproduce the results

Clone the repository or select **Code → Download ZIP** on GitHub and extract the download. From the repository root, create a Python 3.12 environment and run the verification.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python verify.py --figures
```

On Windows, use `py -3.12 -m venv .venv` and `.\.venv\Scripts\Activate.ps1` in PowerShell for the first two steps.

The command checks the archived results, regenerates six LaTeX inputs, and redraws all 13 figures. It runs offline after installation. The historical report is in `outputs/historical.json`, the LaTeX files in `outputs/article/`, and the PDFs in `outputs/figures/`. Use `python verify.py` to skip plotting or `python verify.py --strict-figures` to require an exact match to the reference PDF hashes.

To regenerate the simulated panels from their seeds, run the following command with a new destination directory. This takes considerably longer than checking the archived results.

```bash
python run_simulations.py --rebuild simulation-rebuild
```

## Guide to the results

| Results | Code and data |
| --- | --- |
| Article Figures 1–4 and supplement Figures 1–9 | [Figure guide](scripts/figures/README.md) with the output filenames and plotting inputs |
| Article Tables 6–8 and supplement Tables 3–15 | [Simulation guide](SIMULATIONS.md), [panel results and scripts](supplement/), and [LaTeX table rows](tables/) |
| Supplement Tables 16–17 | [Conditioning and allocation examples](supplement/conditioning_illustration.py) |
| Article Table 9 and supplement Table 18 | [Historical results](empirical/), [verification procedure](historical/README.md), and [table generator](scripts/build_article_tables.py) |

## Historical data

The US 375 and Global 500 panels cover 312 monthly rebalances from January 2000 through December 2025. The repository includes 26 daily strategy return series. These series cover 14 of the 190 rows in the results grid. The other 12 series come from perturbation experiments.

The historical checks recalculate all 224 paired volatility differences from the grid and reproduce the 12 bootstrap intervals for which both daily series are available. The other 212 intervals are archived estimates.

Re-estimating the portfolios requires the original return files from the Kenneth French Data Library. The [data manifest](empirical/vintage_manifest.json) records the source URLs, release headers, and checksums for the 14 files. Later releases at the same URLs may differ. The [re-estimation guide](raw/README.md) describes the supported specifications and the tests that can be run without the original data.

## Citation and license

Habibnia, Ali, and Houman Kazemzadeh (2026). *Quantum Algorithms for High-Dimensional Covariance Matrix Estimation: Statistical Accuracy and Computational Cost*. [Citation metadata](CITATION.cff).

The code is available under the [MIT License](LICENSE-code.txt). The source data are subject to the provider’s terms.
