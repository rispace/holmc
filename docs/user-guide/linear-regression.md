# Bayesian linear regression

Use this model for continuous outcomes with a known noise standard deviation $\sigma$. Each coefficient has an independent Gaussian prior with standard deviation $\tau$, including an intercept if you supply one.

$$
y\mid\theta\sim N(X\theta,\sigma^2 I),\qquad
\theta\sim N(0,\tau^2 I).
$$

## Compare sampled and exact means

```python
import numpy as np
from holmc import BayesianLinearRegression, Langevin

x = np.linspace(-2, 2, 40)
X = np.column_stack([np.ones(len(x)), x])
y = 0.8 + 1.4 * x + np.random.default_rng(17).normal(0, 0.5, len(x))
sigma, tau = 0.5, 2.0
fit = BayesianLinearRegression(noise_sd=sigma, prior_sd=tau).fit(
    X, y, sampler=Langevin(0.2, order=4), chains=4, draws=4000, warmup=1500, seed=42
)
Q = X.T @ X / sigma**2 + np.eye(X.shape[1]) / tau**2
exact = np.linalg.solve(Q, X.T @ y / sigma**2)
print(np.column_stack([exact, fit.summary()["mean"]]))
```

Each row compares the exact and estimated mean for one coefficient. Solving the precision system avoids explicitly forming the inverse.

## Predict a future observation

```python
new = np.array([[1.0, 0.5]])
means = fit.draws @ new.T
future = fit.sample_posterior_predictive(new, seed=43)
for values in (means, future):
    print(np.quantile(values, [0.025, 0.975], axis=0))
```

The first interval describes uncertainty in the mean. The second includes fresh observation noise and will usually be wider. See [result methods](../api/results.md).
