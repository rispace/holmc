# Quickstart

Estimate an intercept and a slope from 40 noisy observations. Each row of the design matrix represents one observation. The column of ones supplies the intercept.

```python
import numpy as np
from holmc import BayesianLinearRegression, Langevin

rng = np.random.default_rng(17)
x = np.linspace(-2, 2, 40)
X = np.column_stack((np.ones_like(x), x))
y = 0.8 + 1.4 * x + rng.normal(0, 0.5, len(x))

model = BayesianLinearRegression(prior_sd=2.0, noise_sd=0.5)
sampler = Langevin(step_size=0.2, order=3, velocity_init="normal")
fit = model.fit(X, y, sampler=sampler, chains=4, warmup=1000, draws=3000, seed=42)

print(fit.chain_draws.shape)
print(fit.summary()["mean"])
print(fit.predict([[1.0, 0.5]]))
```

The first output is `(4, 3000, 2)`. Each chain discards 1,000 warmup transitions and keeps 3,000 coefficient pairs. The second output estimates the intercept and slope in column order. The final value estimates the mean response at $x=0.5$.

## Check sensitivity to the step size

```python
smaller = Langevin(step_size=0.1, order=3, velocity_init="normal")
repeat = model.fit(X, y, sampler=smaller, chains=4, warmup=2000, draws=6000, seed=43)
print(repeat.summary()["mean"] - fit.summary()["mean"])
```

Doubling the step count while halving the step size preserves the simulated time. Compare differences with [Monte Carlo uncertainty](user-guide/diagnostics.md). For binary outcomes, follow the [logistic example](user-guide/logistic-regression.md).

## Interactive tutorials

Install the [notebook extra](installation.md#choose-optional-features) and run these examples in JupyterLab.

- [Linear regression and predictive intervals](https://github.com/rispace/holmc/blob/main/notebooks/01_linear_regression.ipynb)
- [Logistic regression and numerical integration](https://github.com/rispace/holmc/blob/main/notebooks/02_logistic_regression.ipynb)
- [Comparing four Langevin orders](https://github.com/rispace/holmc/blob/main/notebooks/03_compare_orders.ipynb)
- [Checking mini-batch estimates](https://github.com/rispace/holmc/blob/main/notebooks/04_minibatches.ipynb)
