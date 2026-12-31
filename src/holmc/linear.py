import numpy as np
from .results import RegressionResult

class LinearRegressionTarget:
    """Gaussian linear posterior with known noise and a zero-mean Gaussian prior."""

    def __init__(self, X, y, prior_sd=1.0, noise_sd=1.0):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        if X.ndim != 2 or min(X.shape) == 0:
            raise ValueError("X must be a nonempty two-dimensional design matrix.")
        if y.shape != (X.shape[0],):
            raise ValueError("y must be a vector with one value per row of X.")
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError("X and y must contain only finite values.")
        if not np.isfinite(prior_sd) or prior_sd <= 0:
            raise ValueError("prior_sd must be positive and finite.")
        if not np.isfinite(noise_sd) or noise_sd <= 0:
            raise ValueError("noise_sd must be positive and finite.")

        self.dimension = X.shape[1]
        noise_variance = noise_sd**2
        prior_variance = prior_sd**2

        precision = X.T @ X / noise_variance + np.eye(self.dimension) / prior_variance
        linear_term = X.T @ y / noise_variance

        self.scale = float(np.sqrt(np.linalg.eigvalsh(precision)[-1]))
        self._scaled_precision = precision / self.scale**2
        self._scaled_linear_term = linear_term / self.scale

    def gradient(self, x):
        """Evaluate the negative log posterior gradient in scaled coordinates."""
        x = np.asarray(x, dtype=float)
        if x.ndim not in (1, 2) or x.shape[-1] != self.dimension:
            raise ValueError(
                f"x must have shape ({self.dimension},) "
                f"or (n_points, {self.dimension})."
            )
        return x @ self._scaled_precision - self._scaled_linear_term



class BayesianLinearRegression:
    """Bayesian linear regression with known Gaussian observation noise."""

    def __init__(self, prior_sd=1.0, noise_sd=1.0):
        self.prior_sd = prior_sd
        self.noise_sd = noise_sd

    def fit(
        self, X, y, *, sampler, draws, warmup=0, seed=None, chains=None,
        initial_position=None, initial_positions=None,
    ):
        """Sample the coefficient posterior and return a regression result."""
        target = LinearRegressionTarget(
            X, y, prior_sd=self.prior_sd, noise_sd=self.noise_sd
        )
        if chains is None:
            if initial_positions is not None:
                raise ValueError(
                    "Use initial_position for one chain, or specify chains "
                    "with initial_positions."
                )
            coefficients = sampler.sample(
                target, draws=draws, warmup=warmup, seed=seed,
                initial_position=initial_position,
            )
        else:
            if initial_position is not None:
                raise ValueError("Use initial_positions when chains is specified.")
            coefficients = sampler.sample_chains(
                target, chains=chains, draws=draws, warmup=warmup, seed=seed,
                initial_positions=initial_positions,
            )
        return RegressionResult(
            coefficients, family="linear", noise_sd=self.noise_sd
        )