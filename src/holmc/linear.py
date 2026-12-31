"""Bayesian linear regression with a Gaussian prior and known noise level."""

import numpy as np

from ._validation import position, positive, rows
from .results import RegressionResult


class LinearRegressionTarget:
    """Gaussian linear posterior with known noise and a zero-mean Gaussian prior.

    The model is `y = X theta + noise`, with independent `N(0, noise_sd**2)` errors and
    independent `N(0, prior_sd**2)` priors on all coefficients, including any intercept.
    The posterior is Gaussian with precision
    `Q = X.T @ X / noise_sd**2 + I / prior_sd**2` and mean
    `solve(Q, X.T @ y / noise_sd**2)`.

    Parameters
    ----------
    X : array_like
        Design matrix of shape `(n, d)`. Add a column of ones for an intercept.
    y : array_like
        Responses of shape `(n,)`.
    prior_sd : float, default 1.0
        Prior standard deviation of every coefficient.
    noise_sd : float, default 1.0
        Known standard deviation of the observation noise.

    Attributes
    ----------
    n_observations : int
        Number of rows of `X`.
    dimension : int
        Number of columns of `X`.
    scale : float
        Square root of the largest eigenvalue of `Q`. The sampler works with
        `x = scale * theta`, so the scaled gradient has Lipschitz constant 1.

    Raises
    ------
    ValueError
        If the data have the wrong shape or nonfinite entries, or if a standard
        deviation is not positive and finite.
    """

    def __init__(self, X, y, prior_sd=1.0, noise_sd=1.0):
        """Validate the data and precompute the scaled precision and linear term."""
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
        """Evaluate the negative log posterior gradient in scaled coordinates.

        For the negative log posterior `U`, this returns `grad U(x / scale) / scale`. The
        cost per position is `O(d**2)`.

        Parameters
        ----------
        x : array_like
            Scaled position of shape `(d,)` or rows of positions of shape `(n_points, d)`.

        Returns
        -------
        numpy.ndarray
            Gradient with the shape of `x`.

        Raises
        ------
        ValueError
            If `x` has the wrong shape.
        """
        x = position(x, self.dimension)
        return x @ self._scaled_precision - self._scaled_linear_term

    def batch_gradient(self, x, indices):
        """Estimate the full scaled gradient using the specified observation rows.

        Multiply only the likelihood by n / batch size. All requested positions
        use the same observations and receive one copy of the Gaussian prior. The
        estimate is unbiased when the rows are a uniform random subset.

        Parameters
        ----------
        x : array_like
            Scaled position of shape `(d,)` or rows of positions of shape `(n_points, d)`.
        indices : array_like of int
            Nonempty vector of row indices into the data.

        Returns
        -------
        numpy.ndarray
            Gradient estimate with the shape of `x`.

        Raises
        ------
        ValueError
            If `x` has the wrong shape or an index is invalid.
        """
        x = position(x, self.dimension)
        idx = rows(indices, self.n_observations)
        design = self._design[idx] / self.scale
        residual = x @ design.T - self._response[idx]
        return (self.n_observations / idx.size / self._variance) * (
            residual @ design
        ) + self._prior * x


class BayesianLinearRegression:
    """Bayesian linear regression with known Gaussian observation noise.

    All coefficients, including any intercept, have independent zero-mean Gaussian
    priors. The settings are validated when `fit` is called.

    Parameters
    ----------
    prior_sd : float, default 1.0
        Prior standard deviation of every coefficient.
    noise_sd : float, default 1.0
        Known standard deviation of the observation noise. It is not estimated.

    Examples
    --------
    >>> import numpy as np
    >>> from holmc import BayesianLinearRegression, Langevin
    >>> x = np.linspace(-2, 2, 40)
    >>> X = np.column_stack([np.ones_like(x), x])
    >>> y = 0.8 + 1.4 * x + np.random.default_rng(17).normal(0, 0.5, x.size)
    >>> model = BayesianLinearRegression(prior_sd=2.0, noise_sd=0.5)
    >>> fit = model.fit(
    ...     X, y, sampler=Langevin(0.2, order=3), chains=2, draws=500, warmup=200, seed=42
    ... )
    >>> fit.chain_draws.shape
    (2, 500, 2)
    >>> fit.predict([[1.0, 0.5]]).shape
    (1,)
    """

    def __init__(self, prior_sd=1.0, noise_sd=1.0):
        """Store the prior and noise standard deviations."""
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
        """Sample the posterior and return the draws.

        Parameters
        ----------
        X : array_like
            Design matrix of shape `(n, d)`. Include an intercept column if needed.
        y : array_like
            Responses of shape `(n,)`.
        sampler : Langevin
            Sampler settings.
        draws : int
            Number of draws to keep per chain.
        warmup : int, default 0
            Number of initial steps to discard per chain.
        seed : int, optional
            Seed for reproducible draws.
        chains : int, optional
            Number of independent chains. By default a single chain is run.
        initial_position : array_like, optional
            Starting coefficients of shape `(d,)` for a single chain. Use it only when
            `chains` is omitted.
        initial_positions : array_like, optional
            Starting coefficients of shape `(chains, d)`. Use it only with `chains`.

        Returns
        -------
        RegressionResult
            Posterior draws in the original coefficient units.

        Raises
        ------
        ValueError
            If the data, prior, noise level or chain settings are invalid, or if the starting-point
            argument does not match `chains`.
        FloatingPointError
            If a chain becomes nonfinite. Reduce the step size.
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
