# Mini-batches

!!! warning "Experimental feature"
    A stochastic gradient can be unbiased at a fixed position while the sampled distribution remains biased. Compare with a full-data run.

For a subset $B$ of $b$ observations out of $n$, multiply the likelihood gradient by $n/b$ and include the prior gradient once. A fresh subset is drawn without replacement for each gradient round. Both nodes in a round use the same rows.

## Compare three batch sizes

```python
import numpy as np
from holmc import BayesianLogisticRegression, Langevin

X = np.column_stack([np.ones(6), np.linspace(-2, 2, 6)])
y = np.array([0, 1, 0, 1, 1, 1])
model = BayesianLogisticRegression()
estimates = []
for size in (None, 6, 2):
    sampler = Langevin(0.1, order=4, batch_size=size)
    fit = model.fit(X, y, sampler=sampler, chains=2, draws=1500, warmup=500, seed=123)
    estimates.append(fit.predict(X))
    print(size, estimates[-1])
np.testing.assert_array_equal(estimates[0], estimates[1])
```

The default and full-size batch share a random stream. A batch of two introduces extra variation. Compare multiple seeds and smaller steps. Both models still need the complete design for initialization. The precomputed linear precision can make full gradients faster for small coefficient counts.
