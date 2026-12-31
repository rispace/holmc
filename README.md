# HOLMC

Fit Bayesian linear or binary logistic regression with Langevin Monte Carlo. Change
`order` to compare unadjusted Langevin (ULA), kinetic Langevin (KLMC) and the
third- and fourth-order samplers in Algorithms 4.1 and 4.2.

HOLMC is research software. Fixed steps can introduce bias. Check smaller steps,
run independent chains and compare with a reference when possible.

## Install from this checkout

The core package uses Python 3.10+ with NumPy and SciPy. Use Python 3.11 or newer
for the complete notebook and experiment environment. Run these commands in the
directory containing `pyproject.toml`.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
```

On Windows PowerShell activate with `.\.venv\Scripts\Activate.ps1`.
For the interactive tutorials install `python -m pip install -e '.[notebooks]'`
and run `python -m jupyterlab`. For diagnostics alone install `'.[diagnostics]'`.

## Fit a linear model

Supply a finite numeric design matrix with one row per observation and a
one-dimensional response. Add a column of ones for an intercept. All coefficients,
including that intercept, have independent zero-mean Gaussian priors. This model
assumes known Gaussian observation noise.

```python
import numpy as np
from holmc import BayesianLinearRegression, Langevin

x = np.linspace(-2, 2, 40)
X = np.column_stack((np.ones_like(x), x))
y = 0.8 + 1.4 * x + np.random.default_rng(17).normal(0, 0.5, len(x))
new = np.array([[1., -0.5], [1., 0.5]])

model = BayesianLinearRegression(prior_sd=2., noise_sd=0.5)
fit = model.fit(X, y, sampler=Langevin(0.2, order=3, velocity_init="normal"),
                chains=4, warmup=1000, draws=3000, seed=42)
print(fit.summary()["mean"])
print(fit.predict(new))
outcomes = fit.sample_posterior_predictive(new, seed=43)
print(np.quantile(outcomes, [0.025, 0.975], axis=0))
```

## Fit a binary classifier

Reuse the design above and supply labels encoded as 0 or 1. The prediction is
the posterior mean of the class probability. The two probability columns
correspond to class 0 and class 1, in that order.

```python
from holmc import BayesianLogisticRegression

labels = np.random.default_rng(19).binomial(1, 1 / (1 + np.exp(-x)))
classifier = BayesianLogisticRegression(prior_sd=1.)
result = classifier.fit(X, labels, sampler=Langevin(0.2, order=4),
                        chains=4, warmup=1000, draws=3000, seed=42)
print(result.predict_proba(new))
```

Keep preprocessing and feature order consistent across training and prediction.
HOLMC scales the sampling coordinates internally. Both `fit.chain_draws` (chain,
draw, coefficient) and `fit.draws` (pooled draw, coefficient) use the original
coefficient units. With the diagnostics extra, call
`fit.summary(include_diagnostics=True)` for rank-normalized R-hat, bulk and tail
effective sample sizes and mean Monte Carlo standard errors.

## Choose a sampler

| Order | Method | Velocity vectors | Gradient points per step | Sequential rounds |
| --- | --- | ---: | ---: | ---: |
| 1 | ULA | 0 | 1 | 1 |
| 2 | KLMC | 1 | 1 | 1 |
| 3 | HOLMC | 2 | 2 | 1 |
| 4 | HOLMC | 3 | 4 | 2 |

Defaults are full gradients and zero initial velocities. KLMC defaults to friction
2 and HOLMC to 1. For the paper's main velocity settings use
`Langevin(0.2, order=3, friction=1., velocity_init="normal")`.
Omit friction for ULA.

**Experimental mini-batches.** Both models and all orders accept, for example,
`Langevin(0.05, order=4, batch_size=16)` on a design with at least 16 rows.
The estimator rescales only the likelihood. Subsampling changes the dynamics
and can add bias. The paper's guarantees apply to full gradients. Setup still
uses all data. See the [model and sampler guide](docs/model-sampler-interface.md)
for the update equations, limits and custom targets.

## Reproduce the study

```bash
python -m pip install '.[experiments]'
holmc-experiments synthetic --out paper-runs/check
holmc-experiments all --profile paper --download --workers 2 --out paper-runs/full
```

The first command after installation runs a short offline check. The full study
can take hours and fetches three public inputs by explicit request. The
[experiment guide](docs/experiments.md) explains individual cases, offline
data, error definitions, tables and six figures.

## Learn and contribute

1. [Linear regression and predictive uncertainty](notebooks/01_linear_regression.ipynb)
2. [Binary logistic regression and quadrature](notebooks/02_logistic_regression.ipynb)
3. [Comparing orders using Gaussian transport](notebooks/03_compare_orders.ipynb)
4. [Checking mini-batch estimates](notebooks/04_minibatches.ipynb)

For development run `python -m pip install -e '.[dev]'`, `python -m pytest -q`,
`ruff check src tests`, `ruff format --check src tests` and `python -m build`.
The [change log](CHANGELOG.md) lists the changes under development.

[MIT license](LICENSE) © 2026 HOLMC contributors. External data remain subject
to their source terms.
