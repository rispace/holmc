"""Bayesian binary logistic regression with a Gaussian prior."""

import numpy as np
from scipy.special import expit

from ._validation import position, positive, rows
from .results import RegressionResult


class LogisticRegressionTarget:
    """Bernoulli logistic posterior with a zero-mean Gaussian prior.

    Labels follow `P(y = 1) = sigmoid(X theta)`, with independent `N(0, prior_sd**2)`
    priors on all coefficients, including any intercept.

    Parameters
    ----------
    X : array_like
        Design matrix of shape `(n, d)`. Add a column of ones for an intercept.
    y : array_like
        Labels of shape `(n,)`, encoded as 0 and 1.
    prior_sd : float, default 1.0
        Prior standard deviation of every coefficient.

    Attributes
    ----------
    n_observations : int
        Number of rows of `X`.
    dimension : int
        Number of columns of `X`.
    scale : float
        Square root of `lambda_max(X.T @ X) / 4 + 1 / prior_sd**2`, an upper bound on the
        curvature of the negative log posterior. The sampler works with
        `x = scale * theta`, so the scaled gradient has Lipschitz constant at most 1.

    Raises
    ------
    ValueError
        If the data have the wrong shape, `X` has nonfinite entries, a label is not
        0 or 1, or `prior_sd` is not positive and finite.
    """

    def __init__(self, X, y, prior_sd=1.0):
        """Validate the data and precompute the scaled design and prior precision."""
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
        """Evaluate the negative log posterior gradient in scaled coordinates.

        For the negative log posterior `U`, this returns `grad U(x / scale) / scale`. The
        cost per position is `O(n * d)`.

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
        logits = x @ self._scaled_design.T
        residuals = expit(logits) - self._y
        return residuals @ self._scaled_design + self._scaled_prior_precision * x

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
        design = self._scaled_design[idx]
        residual = expit(x @ design.T) - self._y[idx]
        return (self.n_observations / idx.size) * (
            residual @ design
        ) + self._scaled_prior_precision * x


class BayesianLogisticRegression:
    """Bayesian binary logistic regression with a Gaussian prior.

    All coefficients, including any intercept, have independent zero-mean Gaussian
    priors. The prior is validated when `fit` is called.

    Parameters
    ----------
    prior_sd : float, default 1.0
        Prior standard deviation of every coefficient.

    Examples
    --------
    >>> import numpy as np
    >>> from holmc import BayesianLogisticRegression, Langevin
    >>> x = np.linspace(-2, 2, 40)
    >>> X = np.column_stack([np.ones_like(x), x])
    >>> y = np.random.default_rng(19).binomial(1, 1 / (1 + np.exp(-x)))
    >>> fit = BayesianLogisticRegression().fit(
    ...     X, y, sampler=Langevin(0.2, order=4), draws=500, warmup=200, seed=42
    ... )
    >>> fit.predict_proba([[1.0, -0.5], [1.0, 0.5]]).shape
    (2, 2)
    """

    def __init__(self, prior_sd=1.0):
        """Store the prior standard deviation."""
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
        """Sample the posterior and return the draws.

        Parameters
        ----------
        X : array_like
            Design matrix of shape `(n, d)`. Include an intercept column if needed.
        y : array_like
            Labels of shape `(n,)`, encoded as 0 and 1.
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
            If the data, prior or chain settings are invalid, or if the starting-point
            argument does not match `chains`.
        FloatingPointError
            If a chain becomes nonfinite. Reduce the step size.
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
