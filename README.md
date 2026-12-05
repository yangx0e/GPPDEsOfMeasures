# Reproducing the two MFG examples

Choose **Restart Kernel and Run All Cells** in the notebook, or run the matching Python script, e.g. `python section_3_2.py`. Both versions contain the complete experiment: the game, seeded sampling, GP collocation, independent coupled Newton solver, errors and figures. Each file runs on its own in an empty directory after the dependencies are installed. Run one version, not both.

| Notebook | Paper settings | Outputs |
| --- | --- | --- |
| `section_3_2.ipynb` | Circle, common noise; 2,048 collocation laws, 1,024 independent test laws, 40 times including maturity | Global errors and the nine panels of Figure 2 |
| `section_3_3.ipynb` | Two dimensions; 16,384 collocation laws, 200 independent laws, 20 times including maturity | Global errors for the independent laws and Figure 3 for three prescribed laws at time zero |

Use the results link at the top of either notebook to see its table and nine-panel figure. The table puts this run's differences next to the rounded values in the paper. Saved notebook outputs are viewable without a kernel; Run All replaces them with newly computed results.

Use Python 3.10 or 3.11 with `pip install -r requirements.txt`, then start `jupyter lab` in this directory. Both examples use double precision on CPU. No GPU or downloaded datasets are needed.

Start with `cfg` for the paper parameters. In either example, `solve_master_equation` samples the collocation measures, constructs the GP and integrates the collocation values backward. The method `rhs` gives the master equation term by term. The reference solver is separate. In `FiniteDifferenceMFG`, `HJB_FP` evaluates the coupled residual, `Jacobian` applies its derivative, and `solve_mfg` updates both fields by damped Newton iteration.

Use a large-memory CPU server for the full experiments. The 2D GP has 27,541,504 unknowns. Set `MFG_THREADS` for the GP (defaults: 4 and 8) and `MFG_WORKERS` for independent reference solves before starting Python or Jupyter. The latter defaults to one to limit memory. Budget roughly 1.25 GB per reference worker for Section 3.2 and 14 GB for Section 3.3, plus headroom for the main process. The full runs require 39,936 and 3,857 coupled solves, respectively. At maturity we evaluate the terminal cost directly.

All results are newly written under `outputs/section32/` or `outputs/section33/`. `gp.npz`, `reference.npz`, `errors.json` and the figure PDF are outputs, never inputs. The reported differences are against the numerical reference, not an exact solution.

In each archive, `values[k, i, j]` is ordered by comparison time, test measure and spatial point. The last three measures in Section 3.3 are for the figure only. The columns of `diagnostics` in the reference archive are time index, measure index, final Newton residual, mass error and minimum density. The notebook reports the relative error as a ratio. The JSON field `relative_percent` is 100 times this ratio. Different numerical libraries and thread counts may change the last digits.
