# Choosing a sampler

All four methods take a positive fixed step size in scaled coordinates. The order determines the number of velocity vectors and gradient evaluations.

| Order | Method | Velocities | Gradient points | Sequential rounds | Default friction |
| --- | --- | ---: | ---: | ---: | ---: |
| 1 | ULA | 0 | 1 | 1 | — |
| 2 | KLMC | 1 | 1 | 1 | 2 |
| 3 | HOLMC | 2 | 2 | 1 | 1 |
| 4 | HOLMC | 3 | 4 | 2 | 1 |

Order three evaluates both points together. Order four uses that pair to construct two refined positions. Compare gradient counts and elapsed time alongside iterations.

## Set the initial state

```python
from holmc import Langevin, LinearRegressionTarget

target = LinearRegressionTarget([[1, -1], [1, 1]], [-1, 1])
for order in range(1, 5):
    sampler = Langevin(0.2, order=order, velocity_init="normal")
    draws = sampler.sample(target, initial_position=[0, 0], draws=1500, warmup=500, seed=7)
    print(order, draws.mean(axis=0))
```

Positions are specified in coefficient units. The default velocity is zero. Choose `"normal"` for independent standard Gaussian starting velocities. ULA has no velocity or friction.

Warmup discards early transitions. It does not tune the step size. Check agreement at a smaller step before relying on an estimate.
