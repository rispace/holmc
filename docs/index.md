<p align="center">
  <img src="assets/holmc.svg" width="420" alt="HOLMC">
</p>

# Higher-Order Langevin Monte Carlo for Python

Estimate regression coefficients, predict new outcomes and compare Langevin samplers of orders one through four. HOLMC supports Gaussian linear regression, binary logistic regression and custom gradients.

[Install HOLMC](installation.md){ .md-button .md-button--primary }
[Fit your first model](quickstart.md){ .md-button }

## Choose a starting point

- **Continuous outcomes** · [Estimate a regression line and quantify prediction uncertainty](user-guide/linear-regression.md).
- **Binary labels** · [Estimate the probability of class 1](user-guide/logistic-regression.md).
- **Custom distributions** · [Supply a scaled gradient and control individual transitions](api/kernels.md).
- **Algorithm details** · [Explore the model and sampler guide](model-sampler-interface.md).

!!! note "Upgrading from 0.1"
    These pages describe the 0.2 development API. See the [migration guide](migration.md) before updating an existing analysis.
