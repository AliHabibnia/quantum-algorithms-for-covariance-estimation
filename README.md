# Quantum Algorithms for High-Dimensional Covariance Matrix Estimation
## Statistical Accuracy and Computational Cost

Ali Habibnia and Houman Kazemzadeh  
Replication materials for the article and technical supplement, 9 December 2026

## Start here

Clone this repository or download and extract its ZIP archive. Run the commands below from the repository root. Use Python 3.12 in a dedicated environment. On Windows, the activation command is .venv\Scripts\activate.

~~~sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python verify.py --figures
~~~

After package installation the verification runs offline on a CPU. It checks the release hashes, reruns the four simulation verification suites, checks finite examples from Appendices A.1 and A.6, replays the available historical results, exercises the optional historical implementation on synthetic data, regenerates six TeX inputs and draws eleven figures. Omit the last flag to skip plotting. Results go into the outputs directory. Running the checks again replaces those generated reports. The script stops if a required check fails. Some older simulation checks print their own intermediate results.

The recorded environment used Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0, Matplotlib 3.10.8 and scikit-learn 1.8.0. The optional CUDA checks are separate. The simulations evaluate numerical approximations on classical computers. No quantum processor, quantum simulator or quantum runtime is required. The article's quantum cost comparisons use published bounds.

## Rebuild the simulations

~~~sh
python run_simulations.py --rebuild simulation-rebuild
~~~

Choose a new output directory. The full run regenerates the simulated observations, panel estimates, portfolio comparisons, checks and two additional plots. See [SIMULATIONS.md](SIMULATIONS.md) for the experiment map, seed conventions and individual commands. Run the full procedure separately from the short archive verification. Numerical solvers and linear algebra libraries can introduce small floating-point differences. The archived main results use double precision.

## Locate an output

| Article or supplement | Inputs and procedure |
| --- | --- |
| Sections 2, 5, 6 and Appendix A | The scripts under supplement generate the covariance estimates, error budgets, block iterations and threshold diagnostics. The numerical identity checks under scripts illustrate the algebra and do not establish the asymptotic results. |
| Article Figure 2, Table 6 and the rotation and iteration tables in Supplement D.3 | The rotation and refit files under supplement record paired eligibility, residual support, entry errors and loss. The verifier compares 1,380 fixed-fit records and 400 paired refit and update records with the figure inputs. The refit experiment also covers random starts, coordinate errors and fresh concentrated rotations. |
| Sections 6 and 7 and Supplement D | The simulation pipeline generates 16 intermediate TeX files under tables, including two alternative comparison layouts. Fourteen enter the published layout. The rotation, refit and historical inputs are generated separately. |
| Historical study and Appendix D.5 | The empirical directory contains the 190-row grid, 224 paired differences with intervals, control summaries and the data manifest. Daily paths and monthly diagnostics are under scripts/figures/data. See [historical/README.md](historical/README.md) for coverage and tolerances. |
| Article Figure 3 and Supplement Figure 1 | The complete simulation rebuild generates factor_iteration.pdf and conditioning.pdf under its figures directory. |
| Other published figures | See [scripts/figures/README.md](scripts/figures/README.md) for the publication figure pipeline, data conventions and optional SVG output. Stored PDF hashes allow comparison with the Overleaf archive. Rendering may vary with fonts and platform. |
| Supplement E | [evidence_log.md](evidence_log.md) gives the search queries, records and ranks for the targeted review. |

The three historical TeX inputs, two rotation tables and the refit iteration table can be generated separately with the following command. Their reference copies under reference match the corresponding Overleaf files.

~~~sh
python scripts/build_article_tables.py --out outputs/article
~~~

## Scope of the historical replication

The verification recomputes annualised volatility and turnover summaries for 26 supplied daily strategy paths across the two panels. Fourteen match grid settings and twelve are auxiliary perturbation paths. It recomputes all 224 point contrasts from archived grid estimates. Both underlying paths are available for 12 of the 224 bootstrap intervals. The remaining endpoints, including those for nearest-correlation repair, are supplied as archived estimates. The checks do not independently refit those strategies. The optional historical perturbation plot is excluded from the paper because the original perturbation settings could not be established from the archive.

The original French data files are excluded. Their source URLs, vintage headers and SHA-256 hashes are in empirical/vintage_manifest.json. Matching vintages are needed for a new historical fit. Later downloads can have different contents. The [optional re-estimation code](raw/README.md) implements the main threshold and repair grid independently. It has been tested on synthetic inputs and the available baseline paths. Its fit on the original historical vintages remains unverified. It reuses the archived linear-shrinkage path and does not reconstruct the nonlinear benchmark, nested controls or historical perturbations. Matching fitted strategy paths or the original historical analysis archive would permit further checks without relying on this independent implementation.

## Files and licensing

SHA256SUMS covers the distributed files other than itself. The code licence is in LICENSE-code.txt. Source data remain subject to the provider's terms. The Overleaf ZIP contains only the publication sources, required style files and the finished figures. Both documents include the same author disclosure of AI assistance.
