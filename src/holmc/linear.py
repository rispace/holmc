import numpy as np

from ._validation import position, positive, rows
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
        prior_sd = positive(prior_sd, "prior_sd")
        noise_sd = positive(noise_sd, "noise_sd")
        self.n_observations = X.shape[0]
        self.dimension = X.shape[1]
        noise_variance = noise_sd**2
        prior_variance = prior_sd**2

        precision = X.T @ X / noise_variance + np.eye(self.dimension) / prior_variance
        linear_term = X.T @ y / noise_variance

        self.scale = float(np.sqrt(np.linalg.eigvalsh(precision)[-1]))
        self._design = X.copy()
        self._response = y.copy()
        self._variance = noise_variance
        self._prior = 1.0 / (prior_variance * self.scale**2)
        self._scaled_precision = precision / self.scale**2
        self._scaled_linear_term = linear_term / self.scale

    def gradient(self, x):
        """Evaluate the negative log posterior gradient in scaled coordinates."""
        x = position(x, self.dimension)
        return x @ self._scaled_precision - self._scaled_linear_term

    def batch_gradient(self, x, indices):
        """Estimate the full scaled gradient using the specified observation rows.

        Multiply only the likelihood by n / batch size. All requested positions
        use the same observations and receive one copy of the Gaussian prior.
        """
        x = position(x, self.dimension)
        idx = rows(indices, self.n_observations)
        design = self._design[idx] / self.scale
        residual = x @ design.T - self._response[idx]
        return (self.n_observations / idx.size / self._variance) * (
            residual @ design
        ) + self._prior * x


class BayesianLinearRegression:
    """Bayesian linear regression with known Gaussian observation noise."""

    def __init__(self, prior_sd=1.0, noise_sd=1.0):
        self.prior_sd = prior_sd
        self.noise_sd = noise_sd

    def fit(
        self,
        X,
        y,
        *,
        sampler,
        draws,
        warmup=0,
        seed=None,
        chains=None,
        initial_position=None,
        initial_positions=None,
    ):
        """Fit an n-by-d design and length-n response. Include an intercept column if needed.

        Pass initial_position for a single chain or initial_positions for multiple
        chains. Input positions and returned coefficient draws are in original units.
        """
        target = LinearRegressionTarget(X, y, prior_sd=self.prior_sd, noise_sd=self.noise_sd)
        if chains is None:
            if initial_positions is not None:
                raise ValueError(
                    "Use initial_position for one chain, or specify chains "
                    "with initial_positions."
                )
            coefficients = sampler.sample(
                target,
                draws=draws,
                warmup=warmup,
                seed=seed,
                initial_position=initial_position,
            )
        else:
            if initial_position is not None:
                raise ValueError("Use initial_positions when chains is specified.")
            coefficients = sampler.sample_chains(
                target,
                chains=chains,
                draws=draws,
                warmup=warmup,
                seed=seed,
                initial_positions=initial_positions,
            )
        return RegressionResult(coefficients, family="linear", noise_sd=self.noise_sd)
