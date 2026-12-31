# Chain diagnostics

Install the [diagnostics extra](../installation.md) and start independent chains at different positions. Keep the chain axis until you finish checking convergence.

```python
import numpy as np
from holmc import BayesianLinearRegression, Langevin

x = np.linspace(-1, 1, 30)
X = np.column_stack([np.ones_like(x), x])
y = x + np.random.default_rng(12).normal(size=len(x))
fit = BayesianLinearRegression().fit(
    X,
    y,
    sampler=Langevin(0.2, order=3),
    chains=4,
    draws=4000,
    warmup=1000,
    initial_positions=[[-2, -2], [-2, 2], [2, -2], [2, 2]],
    seed=11,
)
summary = fit.summary(include_diagnostics=True)
for key in ("mean", "rhat", "ess_bulk", "ess_tail", "mcse_mean"):
    print(key, summary[key])
```

| Quantity | Interpretation |
| --- | --- |
| `rhat` | Values near one indicate agreement among chains. |
| `ess_bulk` | Effective sample size for the central part of the distribution. |
| `ess_tail` | Effective sample size for tail estimates. |
| `mcse_mean` | Estimated Monte Carlo uncertainty of each mean in coefficient units. |

The implementation requires at least two chains and four draws per chain. Those are computational minima. For inference, check that Monte Carlo uncertainty is small relative to the differences you care about.

If chains disagree, inspect their trajectories and consider longer warmup. If estimates vary with the step size beyond Monte Carlo uncertainty, investigate discretization bias.
