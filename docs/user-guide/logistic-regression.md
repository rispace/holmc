# Bayesian logistic regression

For a binary label, the model assigns probability $s(x^\top\theta)$ to class 1, where $s(z)=1/(1+e^{-z})$. Encode labels as 0 and 1. Add an intercept explicitly.

## Estimate class probabilities

```python
import numpy as np
from scipy.special import expit
from holmc import BayesianLogisticRegression, Langevin

x = np.linspace(-2, 2, 40)
X = np.column_stack([np.ones(len(x)), x])
y = np.random.default_rng(17).binomial(1, expit(-0.3 + 1.5 * x))
fit = BayesianLogisticRegression(prior_sd=1.0).fit(
    X, y, sampler=Langevin(0.2, order=4), chains=4, warmup=2000, draws=4000, seed=42
)
new = np.array([[1.0, -1.0], [1.0, 0.0], [1.0, 1.0]])
print(fit.predict_proba(new))
probabilities = expit(fit.draws @ new.T)
print(np.quantile(probabilities, [0.025, 0.975], axis=0))
```

The two columns of `predict_proba` correspond to class 0 and class 1. The second column also equals `fit.predict(new)`. Compute credible limits by transforming each draw before taking quantiles. For a future binary outcome, use `fit.sample_posterior_predictive(new, seed=43)`.

## Use your own data

Estimate any centering and scaling parameters on the training set, then reuse them at prediction time. Preserve the training column order and the meaning of class 1.
