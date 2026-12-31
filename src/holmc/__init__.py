"""Bayesian regression with higher-order Langevin Monte Carlo.

The package fits Bayesian linear and binary logistic regression with Langevin
samplers of orders one to four. A typical analysis uses three objects.

* A model, `BayesianLinearRegression` or `BayesianLogisticRegression`, holds the
  prior and, for linear regression, the known noise level.
* A sampler, `Langevin`, holds the order, step size and friction.
* A result, `RegressionResult`, holds the posterior draws and makes predictions.

`LinearRegressionTarget` and `LogisticRegressionTarget` expose the scaled
gradients for custom loops. Single-step updates live in `holmc.kernels`.

Examples
--------
>>> import numpy as np
>>> from holmc import BayesianLinearRegression, Langevin
>>> X = np.column_stack([np.ones(20), np.linspace(-1, 1, 20)])
>>> y = 0.5 + 2.0 * X[:, 1]
>>> fit = BayesianLinearRegression(noise_sd=0.5).fit(
...     X, y, sampler=Langevin(step_size=0.2, order=3), draws=200, warmup=100, seed=1
... )
>>> fit.draws.shape
(200, 2)
"""

from .linear import BayesianLinearRegression, LinearRegressionTarget
from .logistic import BayesianLogisticRegression, LogisticRegressionTarget
from .results import RegressionResult
from .sampling import Langevin

__all__ = [
    "BayesianLinearRegression",
    "BayesianLogisticRegression",
    "Langevin",
    "LinearRegressionTarget",
    "LogisticRegressionTarget",
    "RegressionResult",
]
