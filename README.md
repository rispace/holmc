<h1 align="center">
  <img src="docs/assets/holmc.svg" width="420" alt="HOLMC">
</h1>

<p align="center"><strong>Higher-order Langevin Monte Carlo for Python</strong></p>

<p align="center">
  <a href="#installation"><img src="https://img.shields.io/badge/python-3.10%2B-3776AB?logo=python&amp;logoColor=white" alt="Python 3.10+"></a>
  <a href="CHANGELOG.md"><img src="https://img.shields.io/badge/status-alpha-217ACA" alt="Development status: alpha"></a>
  <a href=".github/workflows/tests.yml"><img src="https://img.shields.io/badge/tests-pytest-087E99?logo=pytest&amp;logoColor=white" alt="Test suite: pytest"></a>
  <a href="#tutorials"><img src="https://img.shields.io/badge/Jupyter-tutorials-C65C19?logo=jupyter&amp;logoColor=white" alt="Jupyter tutorials"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-07856D" alt="MIT license"></a>
</p>

<p align="center">
  <a href="#installation">Installation</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#tutorials">Tutorials</a> ·
  <a href="docs/model-sampler-interface.md">Model and sampler guide</a>
</p>

HOLMC draws approximate posterior samples for **Bayesian linear and binary
logistic regression**. Change `order` to compare four Langevin samplers with
the same model and data. For custom targets, use the
[single-step interface](#custom-sampling-loops) to control each transition.

## Installation

The core library requires Python 3.10+, NumPy and SciPy. For this development
version, run the following commands from the directory containing `pyproject.toml`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

On Windows PowerShell, activate the environment with `.\.venv\Scripts\Activate.ps1`.

| Optional features | Install from this checkout |
| --- | --- |
| Chain diagnostics | `python -m pip install '.[diagnostics]'` |
| JupyterLab, plots and diagnostics | `python -m pip install -e '.[notebooks]'` |
| Testing and development | `python -m pip install -e '.[dev]'` |

Use Python 3.11 or newer for the notebook and development environments.

## Quickstart

Both models take a numeric design matrix `X` of shape `(n, d)` and a response
vector `y` of length `n`. Add a column of ones for an intercept. All coefficients,
including the intercept, have independent zero-mean Gaussian priors.

### Linear regression

Fit a line with known Gaussian noise and estimate its mean response at two new
predictor values.

```python
import numpy as np
from holmc import BayesianLinearRegression, Langevin

rng = np.random.default_rng(17)
x = np.linspace(-2, 2, 40)
X = np.column_stack((np.ones_like(x), x))
y = 0.8 + 1.4 * x + rng.normal(0, 0.5, len(x))

model = BayesianLinearRegression(prior_sd=2.0, noise_sd=0.5)
fit = model.fit(
    X, y,
    sampler=Langevin(step_size=0.2, order=3, velocity_init="normal"),
    chains=4, warmup=1000, draws=3000, seed=42,
)

new = np.array([[1.0, -0.5], [1.0, 0.5]])
print(fit.summary()["mean"])  # Intercept and slope
print(fit.predict(new))       # Posterior mean responses
```

To get a 95% predictive interval for a future observation, include the
observation noise in each draw.

```python
outcomes = fit.sample_posterior_predictive(new, seed=43)
print(np.quantile(outcomes, [0.025, 0.975], axis=0))
```

### Binary logistic regression

Encode labels as 0 or 1. Each row of `predict_proba` gives the posterior mean
probabilities for classes 0 and 1, respectively.

```python
import numpy as np
from holmc import BayesianLogisticRegression, Langevin

x = np.linspace(-2, 2, 40)
X = np.column_stack((np.ones_like(x), x))
y = np.random.default_rng(19).binomial(1, 1 / (1 + np.exp(-x)))

classifier = BayesianLogisticRegression(prior_sd=1.0)
result = classifier.fit(
    X, y,
    sampler=Langevin(step_size=0.2, order=4),
    chains=4, warmup=1000, draws=3000, seed=42,
)

new = np.array([[1.0, -0.5], [1.0, 0.5]])
print(result.predict_proba(new))
```

### Check the draws

Keep the feature order and preprocessing consistent when predicting.
HOLMC scales the sampling coordinates internally and returns draws in the
original coefficient units.

| Attribute | Shape |
| --- | --- |
| `fit.chain_draws` | `(chains, draws, coefficients)` |
| `fit.draws` | `(chains * draws, coefficients)` |

With the diagnostics extra, `fit.summary(include_diagnostics=True)` reports
rank-normalized R-hat, bulk and tail effective sample sizes, and Monte Carlo
standard errors for the means. **Fixed steps can introduce bias** even when
chains agree. Repeat the fit with a smaller step size and compare estimates.

## Choose a sampler

| Order | Method | Velocity vectors | Gradients per step | Sequential rounds |
| --- | --- | ---: | ---: | ---: |
| 1 | Unadjusted Langevin (ULA) | 0 | 1 | 1 |
| 2 | Kinetic Langevin (KLMC) | 1 | 1 | 1 |
| 3 | Third-order HOLMC | 2 | 2 | 1 |
| 4 | Fourth-order HOLMC | 3 | 4 | 2 |

Order three evaluates two gradient points together. Order four uses those
gradients to refine a second pair of points. Compare the cost per step as
well as the number of iterations.

The default is order one with full gradients. Velocities start at zero unless
you set `velocity_init="normal"`. Default friction is 2 for KLMC and 1 for
HOLMC. Omit friction for ULA.

**Experimental mini-batches.** Both models support
`Langevin(step_size=0.05, order=4, batch_size=16)` on designs with at least
16 rows. Each round draws one subset without replacement and rescales only
the likelihood contribution. Setup still uses the full design. Subsampling
can introduce additional bias, so compare with a full-gradient fit.

## Custom sampling loops

Use `make_kernel` to inspect velocities, supply random draws or record
checkpoints. This example targets a standard Gaussian in three dimensions.

```python
import numpy as np
from holmc.kernels import make_kernel

rng = np.random.default_rng(42)
kernel = make_kernel(order=4, step_size=0.2)
advance = kernel.bind_gradient(lambda x: x)
state = np.zeros((kernel.order, 3))
for _ in range(100):
    state = advance(state, rng.standard_normal(state.shape))
print(state[0])  # Position after 100 transitions
```

See the [model and sampler guide](docs/model-sampler-interface.md#single-step-updates)
for coordinate scaling, gradient shapes and initialization.

## Tutorials

Install the notebook extra, then run `python -m jupyterlab`. Each tutorial
runs independently.

| Notebook | What you will check |
| --- | --- |
| [01 · Linear regression](notebooks/01_linear_regression.ipynb) | Compare estimates with the exact posterior and distinguish mean and predictive intervals. |
| [02 · Logistic regression](notebooks/02_logistic_regression.ipynb) | Check predicted probabilities against numerical integration. |
| [03 · Comparing orders](notebooks/03_compare_orders.ipynb) | Track Gaussian Wasserstein error and compare iterations with gradient counts. |
| [04 · Mini-batches](notebooks/04_minibatches.ipynb) | Verify the gradient estimator by enumerating subsets and compare predictions. |

## Development

Install the development extra and run the same checks used by the
[test and build workflow](.github/workflows/tests.yml).

```bash
python -m pytest -q
ruff check src tests docs
ruff format --check src tests docs
python -m build
```

[Change log](CHANGELOG.md) · [MIT license](LICENSE) · © 2026 HOLMC contributors
