# Citing HOLMC

Report the exact software version alongside the sampler order, step size, friction, initialization, warmup, retained draws, number of chains and seed. Include the batch size when using stochastic gradients.

```python
from importlib.metadata import version

print("HOLMC", version("holmc"))
```

For a development checkout, also record the commit with `git rev-parse HEAD`. If your checkout contains local changes, archive those changes with your analysis.

## Software citation

Replace the version placeholder with the version you used.

```bibtex
@misc{holmc_software,
  author = {{HOLMC contributors}},
  title  = {{HOLMC}: Higher-Order Langevin Monte Carlo for Python},
  note   = {Software, version VERSION},
  url    = {https://github.com/rispace/holmc}
}
```

Use the [package release history](https://pypi.org/project/holmc/#history) to identify a published release. Cite the underlying mathematical work and any datasets separately.
