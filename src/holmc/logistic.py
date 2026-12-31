import numpy as np
from scipy.special import expit

from ._validation import position, positive, rows
from .results import RegressionResult


class LogisticRegressionTarget:
    """Bernoulli logistic posterior with a zero-mean Gaussian prior."""

    def __init__(self, X, y, prior_sd=1.0):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)

        if X.ndim != 2 or min(X.shape) == 0:
            raise ValueError("X must be a nonempty two-dimensional design matrix.")
        if y.shape != (X.shape[0],):
            raise ValueError("y must be a vector with one value per row of X.")
        if not np.isfinite(X).all():
            raise ValueError("X must contain only finite values.")
        if not np.all((y == 0) | (y == 1)):
            raise ValueError("y must contain only 0 and 1.")
        prior_sd = positive(prior_sd, "prior_sd")
        self.n_observations = X.shape[0]
        self.dimension = X.shape[1]
        prior_precision = 1.0 / prior_sd**2

        # Bernoulli likelihood curvature is bounded by X.T @ X / 4.
        curvature_bound = np.linalg.eigvalsh(X.T @ X)[-1] / 4 + prior_precision
        self.scale = float(np.sqrt(curvature_bound))
        self._scaled_design = X / self.scale
        self._scaled_prior_precision = prior_precision / curvature_bound
        self._y = y.copy()

    def gradient(self, x):
        """Evaluate the negative log posterior gradient in scaled coordinates."""
        x = position(x, self.dimension)
        logits = x @ self._scaled_design.T
        residuals = expit(logits) - self._y
        return residuals @ self._scaled_design + self._scaled_prior_precision * x

    def batch_gradient(self, x, indices):
        """Estimate the full scaled gradient using the specified observation rows.

        Multiply only the likelihood by n / batch size. All requested positions
        use the same observations and receive one copy of the Gaussian prior.
        """
        x = position(x, self.dimension)
        idx = rows(indices, self.n_observations)
        design = self._scaled_design[idx]
        residual = expit(x @ design.T) - self._y[idx]
        return (self.n_observations / idx.size) * (
            residual @ design
        ) + self._scaled_prior_precision * x


class BayesianLogisticRegression:
    """Bayesian binary logistic regression with a Gaussian prior."""

    def __init__(self, prior_sd=1.0):
        self.prior_sd = prior_sd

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
        target = LogisticRegressionTarget(X, y, prior_sd=self.prior_sd)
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
        return RegressionResult(coefficients, family="logistic")
