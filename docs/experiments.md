# Reproduce the numerical experiments

[Quickstart](../README.md) · [Algorithms and API](model-sampler-interface.md)

Use Python 3.11 for the reference environment. The numerical checks used NumPy
2.4.6, SciPy 1.17.1 and ArviZ Stats 0.8.0. Run from the checkout after activating
an environment. To reproduce those versions use

```bash
python -m pip install '.[experiments]' 'numpy==2.4.6' 'scipy==1.17.1' 'arviz-stats==0.8.0'
holmc-experiments --help
holmc-experiments synthetic --out paper-runs/offline-check
holmc-experiments all --out paper-runs/check --download --workers 2
```

The default `quick` profile tests the data loaders, algorithms, error calculations
and plots. It reduces dimensions, simulation lengths and sample sizes. Its
simulated reference errors can exceed the study tolerances. Use these results
only to check installation and execution.

## Run the full study

```bash
holmc-experiments all --profile paper --out paper-runs/full --workers 2 --download
python docs/compare_costs.py paper-runs/full
holmc-experiments plot --out paper-runs/full
```

The full study is CPU intensive, particularly the logistic and image ensembles.
Allow hours. Run individual cases to spread the work across sessions. Each case
creates a new directory under `--out` and refuses to overwrite one. Use a fresh
output parent after an interrupted case. Only `plot` replaces existing figures.
The default is one worker. More workers use more memory. Gaussian propagation
runs serially. Parallel jobs use separate processes for synthetic logistic
targets, Wisconsin configurations and image chains or configurations.

For example, a standalone Air Quality run using local inputs needs only

```bash
holmc-experiments air --profile paper --data paper-runs/data --out paper-runs/air-study
python docs/compare_costs.py paper-runs/air-study --case air
```

| Case | Paper setting | Main error and tolerance | Output figure |
| --- | --- | --- | --- |
| `linear` | Synthetic linear, $n=4d$, two precision ratios | Exact position $W_2$, 0.1 | `linear-dimension.pdf` |
| `air` | CO concentration, 7,344 rows, 9 coefficients | Exact position $W_2$, 0.001 | `air-iterations.pdf` |
| `logistic` | Synthetic binary, four trials at each design point | Sliced $W_2$, 0.1 | `logistic-synthetic.pdf` |
| `wisconsin` | Binary diagnosis, 569 rows, 31 coefficients | Sliced $W_2$, 0.02 | `wisconsin.pdf` |
| `image` | 4,096 pixels, smooth log-cosh edge prior | Sliced and maximum edge $W_2$, 0.01 | `image-posterior.pdf`, `image-errors.pdf` |

The `synthetic` selector runs `linear` and `logistic`. The `all` selector runs
all five. The plot command reads existing results without fetching inputs or
rerunning the samplers.

## Public inputs and transformations

The package does not bundle the observations. Supply these original files
under `--data` (default `paper-runs/data`) or opt into downloading missing files
with `--download`. The [input registry](../src/holmc/experiments/_common.py)
lists the source URLs and SHA-256 hashes. A checksum mismatch stops the run
and preserves the local file. Follow each provider's terms and cite the data
source when reporting results.

* **air.zip** — [UCI Air Quality, De Vito (2008)](https://doi.org/10.24432/C59K5F).
  Keep the original ZIP. Drop missing values including −200 in the response
  and eight selected columns. Standardize five sensors, temperature and two
  humidity variables. Add an intercept and initialize at zero.
* **wdbc.zip** — [UCI Breast Cancer Wisconsin (Diagnostic), Wolberg et al. (1993)](https://doi.org/10.24432/C5DW2B).
  Drop the ID, encode M as 1, standardize 30 measurements and add an intercept.
  Start at zero with prior precision 25 on every coefficient.
* **camera.png** — [Lav Varshney's camera photograph in scikit-image 0.26.0](https://raw.githubusercontent.com/scikit-image/scikit-image/v0.26.0/src/skimage/data/camera.png).
  Use rows and columns 224 through 287 (zero-based), divide by 255 and add
  independent Gaussian noise of standard deviation 0.1. Start all orders at
  the same corrupted image. No separate compiled image kernel is required.

## Read the results

Each case stores a `run.json` with the profile, versions, root seed and any
input hash. The regression seed is 20261208 and the image seed is 20261230.
`reference.json` records target information or HMC diagnostics and calibration.
The image case also records reconstruction RMSE.

* `summary.csv` has one row per configuration and tolerance. A blank
  `iteration` means the method missed the tolerance. A blank friction denotes ULA.
* `costs.csv` selects the smallest qualifying iteration count per target,
  order, friction, metric, run and tolerance. Ties choose the smaller step.
  A miss leaves step and cost fields empty.
* `curves.npz` contains checkpoint and error columns indexed by the `curve`
  field in `summary.csv`. It also stores Wisconsin repeats or image arrays,
  selected edge indices, calibration samples and individual edge trajectories.

Inspect the Air Quality fourth-order trajectory at step 0.8 with

```python
import csv
from pathlib import Path
import numpy as np

folder = Path("paper-runs/full/air")
with (folder / "summary.csv").open() as stream:
    row = next(
        r
        for r in csv.DictReader(stream)
        if r["order"] == "4" and r["step"] == "0.8" and r["friction"] == "1"
    )
with np.load(folder / "curves.npz") as curves:
    iteration, error = curves[row["curve"]].T
print(row["iteration"], row["bias"], error[-1])
```

The [regression costs](regression-costs.csv) and [image costs](image-costs.csv)
are archived primary results from the December 30 study. The comparison script
checks selected steps, iterations, gradients and rounds for all 120 rows,
including misses. It exits with a nonzero status on differences. It excludes
the additional tolerances and friction sensitivity runs. Floating-point
libraries, HMC acceptance decisions and random number implementations may
affect crossings. Inspect the curves and calibration before interpreting a
difference. The runner computes fresh results without reading the archives.

## What the comparison measures

All four orders use full gradients at scaled steps 0.025, 0.05, 0.1, 0.2, 0.4
and 0.8. Velocities start independently from standard normals. Friction is 1
for orders 2–4. The Gaussian runs repeat at friction 2. KLMC in the experiments
uses a quadrature factor for its covariance. The public KLMC sampler uses the
equivalent analytic covariance with a Cholesky factor, so seeded paths can differ.

A hit is the first recorded checkpoint that stays within tolerance for the
remaining checkpoints. Gaussian runs require stability and qualifying limiting
bias. Sampled targets require at least three checkpoints including the hit.
Costs count one trajectory, excluding tuning, data setup, reference draws and
diagnostics. In order 1 through 4 each step costs 1, 1, 2 and 4 gradient
evaluations in 1, 1, 1 and 2 rounds. Fewer iterations can cost more gradients.
The results describe position distributions at specific checkpoints. They
cannot establish a general complexity bound or guarantee improved performance.

### Gaussian comparisons

Use observation variance 1 and prior variance 10. Synthetic dimensions are
16, 32, 64, 128, 256 and 512, each with precision ratio 4 and 16. Start one
posterior standard deviation from the mean in each eigenmode. Propagate the
mean and covariance of each mode analytically. The stable discrete Lyapunov
solution gives stationary bias. Extra synthetic tolerances are 0.05 and 0.2.
The Air Quality figure compares all orders at step 0.8, while the cost table
optimizes over the entire grid.

### Logistic comparisons

Use the same dimensions and curvature bounds for the synthetic data. Group
identical rows using exact binomial counts. With prior precision one, start
one unit away in each Hessian-scaled coordinate. Also score tolerance 0.075.
For Wisconsin compute the pointwise median across three independent ensembles
through iteration 800. Each setting uses 512 independent endpoints and 128
fixed random directions. The sliced distance matches sorted projected
quantiles and averages squared errors before taking a square root. A small
sliced error alone cannot certify a full-dimensional Wasserstein tolerance.

### Image comparisons and reference checks

In the image case use 2,048 independent endpoints, 128 random directions and
the ten highest-contrast edges of the noisy crop. The worst edge score is
the maximum one-dimensional distance among these edges. The grid covers
40 steps. An independent follow-up covers 80 steps at 0.8. Keep the two
runs separate.

Both non-Gaussian experiments use four Metropolis-corrected HMC chains with
512 warmup steps. Each retains 4,096 draws for logistic regression or 8,192
for imaging. Two chains supply reference quantiles. The other two estimate
finite-sample error. The paper profile checks rank-normalized R-hat, bulk and
tail ESS, energy errors and held-out resolution. Quick runs skip those
acceptance thresholds.
