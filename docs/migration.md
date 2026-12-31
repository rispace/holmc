# Migrating from 0.1

Version 0.2 separates the model, the transition rule and the fitted draws. Existing 0.1 scripts require changes. To reproduce an older analysis, keep a separate environment with `python -m pip install holmc==0.1` and the [legacy documentation](https://rispace.github.io/higher-order-Langevin-dynamics/).

## Translate an existing fit

| 0.1 sampler | New model | Order |
| --- | --- | --- |
| `HoLMCSamplerO3Regression` | `BayesianLinearRegression` | 3 |
| `HoLMCSamplerO4Regression` | `BayesianLinearRegression` | 4 |
| `HoLMCSamplerO3Classification` | `BayesianLogisticRegression` | 3 |
| `HoLMCSamplerO4Classification` | `BayesianLogisticRegression` | 4 |

Replace `O3Params` or `O4Params` with explicit sampler settings. Pass the prior and known observation standard deviation to the model. Supply the chain lengths and seed to `fit`.

```python
from holmc import BayesianLogisticRegression, Langevin

model = BayesianLogisticRegression(prior_sd=1.0)
sampler = Langevin(step_size=0.1, order=4, friction=1.0)
fit = model.fit([[1, -1], [1, 0], [1, 1]], [0, 0, 1],
                sampler=sampler, warmup=500, draws=2000, seed=17)
print(fit.predict_proba([[1, 0.5]]))
```

## Validate the change

Check intercept handling, feature scaling, label encoding and prior units. Compare posterior summaries and predictions on a small fixed dataset. Matching seeds alone cannot establish equivalent sampling behavior. Keep any grid search or application-specific evaluation in your analysis code.
