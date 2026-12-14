# KAEL benchmark V14.2

This directory contains the five search policies, virtual conductivity landscapes, simulation runner and paired analysis for the KAEL benchmark. Run the commands below from this directory using Python 3.10. The benchmark has its own dependencies and runs independently of the main KAEL package.

## Try the synthetic example

```sh
python -m pip install -r requirements.txt
python smoke.py
```

The example generates a small artificial candidate pool in memory. It runs all five methods for eight rounds and checks for duplicate random streams, finite regret values and monotonic best-so-far performance. A successful run prints `PASS | synthetic example | 5 methods | 8 rounds | 40 rows`. The example tests the workflow. Its values have no experimental interpretation.

## Run the study benchmark

The study input tables and simulation records are distributed separately from the code. Keep the directory name `v14_2` and place the original CSV files in its `data/` subdirectory. The runner checks their SHA-256 hashes against `protocol.json`. Preserve the original encoding, row order and line endings.

| File | Role | Columns |
| --- | --- | --- |
| `raw_literature_36.csv` | Initial literature observations | `id, formula, stacking, c, nv, delta_li, phi, chi, sigma, source` |
| `raw_all_47.csv` | Training data for the independent landscape models | Same columns as the literature table |
| `candidate_pool_570.csv` | Unique candidate compositions | `id, formula, c, nv, phi, chi, er_fraction` |

The column `sigma` gives conductivity in mS cm⁻¹. The columns `phi`, `nv` and `er_fraction` give cationic potential, lithium vacancy content and the Er fraction among Er and In. Stacking labels are `hcp` or `ccp`.

```sh
python preflight.py
python run_v14_2.py --n-jobs 1
python checkpoints.py
```

The full simulation is computationally intensive. Increase `--n-jobs` to use more workers. Use `--regen-oracles` to rebuild cached landscapes. The preflight check compares phase predictions with the 16 Er–In–Cl training labels in the 47-row table. This is an in-sample consistency check. The landscape generator preserves the measured phases for the 11 matching pool compositions. Each search policy sees only the observations available to it at that round.

## Design and outputs

- `oracles.py` fits three Gaussian process models, a random forest and a gradient boosting model. Each family yields 30 bootstrap landscapes and one descriptive full-data landscape. The same landscapes are evaluated at 0% and 5% multiplicative observation noise.
- `methods.py` implements KAEL, KAEL without the formula prior, KAEL without active learning, phase-aware GP-EI and random search. The initial observations include the two end members. Every round adds two candidates.
- `run_v14_2.py` writes 12,400 method-round rows to `results/raw_runs.csv` and generates `summary.csv`, `curve_data.csv`, `paired_comparisons.csv`, diagnostic plots and an audit report. The fixed landscapes are descriptive. Inference uses 30 paired bootstrap landscapes per condition.
- `checkpoints.py` reports rounds 1, 2, 4 and 8. For each metric it averages the ten condition means for each method, then computes `100 × (1 − KAEL mean / comparator mean)`. A negative reduction means KAEL had a higher error or regret. The count of favorable comparisons uses the per-condition two-sided Wilcoxon tests with Holm correction across comparators within each metric and round. Random search makes no ceiling prediction.

The public runner computes all five methods from scratch. The input hashes, seed hierarchy, policy calculations and statistical tests follow the original analysis. The public protocol includes the original protocol hash and clarifies the scope of phase checking. Floating-point optimization can vary across numerical libraries and platforms.
