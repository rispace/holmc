# HOLMC

HOLMC is a Python package for Bayesian linear and binary logistic regression
with Langevin dynamics of orders 1 through 4. A common fitting interface lets
you switch between unadjusted Langevin, kinetic Langevin, and third- and
fourth-order HOLMC by changing the sampler's `order` argument.

Both models use independent, zero-mean Gaussian priors on their coefficients.
Linear regression uses a known observation standard deviation.

## Installation

Use Python 3.10 or newer. From the project directory, create a virtual
environment and install the development package in editable mode.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

On Windows PowerShell, activate the environment with
`.\.venv\Scripts\Activate.ps1`.

Install the optional dependencies if you want to run the notebooks and compute
chain diagnostics.

```bash
python -m pip install jupyterlab matplotlib arviz-stats
```

Launch JupyterLab from the project directory.

```bash
python -m jupyterlab
```

## Quickstart

Fit a Bayesian linear regression, summarize its coefficients, and predict at
two new predictor values. The first column of `X` and `X_new` is the intercept.

```python
import numpy as np

from holmc import BayesianLinearRegression, Langevin

X = np.array([[1.0, -1.0], [1.0, 0.0], [1.0, 1.0]])
y = np.array([-1.0, 1.0, 3.0])
X_new = np.array([[1.0, 0.5], [1.0, 1.5]])

model = BayesianLinearRegression(prior_sd=2.0, noise_sd=1.0)
sampler = Langevin(order=3, step_size=0.2)

fit = model.fit(
    X,
    y,
    sampler=sampler,
    chains=4,
    warmup=1_000,
    draws=2_000,
    seed=42,
    initial_positions=[
        [-2.0, -2.0],
        [-2.0,  2.0],
        [ 2.0, -2.0],
        [ 2.0,  2.0],
    ],
)

summary = fit.summary()
print("Posterior coefficient means:", summary["mean"])
print("Predicted mean responses:", fit.predict(X_new))

predictive = fit.sample_posterior_predictive(X_new, seed=43)
lower, upper = np.quantile(predictive, [0.025, 0.975], axis=0)
print("95% predictive intervals:", np.column_stack([lower, upper]))
```

`fit.chain_draws` has shape `(chain, draw, coefficient)`. `fit.draws` pools the
chains for prediction. If `arviz-stats` is installed, use
`fit.summary(include_diagnostics=True)` to include split R-hat, bulk and tail
effective sample size, and Monte Carlo standard error for the mean.

For binary outcomes coded as `0` and `1`, use `BayesianLogisticRegression`.
It has the same `.fit()` interface and provides `fit.predict_proba(X_new)`,
with columns for classes `0` and `1` in that order.

The step size in the example is in the sampler's scaled coordinates. It is
specific to this demonstration. Compare step sizes on your own model, since
fixed-step Langevin sampling can introduce discretization bias. Chain
diagnostics assess agreement and sampling variability across the retained draws.

## Demonstration notebooks

| Notebook | What it covers |
| --- | --- |
| [01 · Bayesian linear regression](notebooks/01_linear_regression.ipynb) | Fit four chains, check coefficient estimates against the exact Gaussian posterior, and plot uncertainty in the mean response and in new observations. |
| [02 · Bayesian logistic regression](notebooks/02_logistic_regression.ipynb) | Fit a binary model, check predicted probabilities against numerical integration, and plot uncertainty in the probability curve. |
| [03 · Comparing Langevin orders](notebooks/03_compare_orders.ipynb) | Compare iterations and gradient evaluations across all four orders at a common Wasserstein error tolerance on a Gaussian posterior. |

## Development

Run the sampler tests from the project directory:

```bash
python -m pip install pytest
python -m pytest -q
```

See the [model and sampler interface](docs/model-sampler-interface.md) for how
regression targets expose their gradients to the Langevin kernels.