"""Posterior draws, summaries and predictions for fitted regressions."""

import numpy as np
from scipy.special import expit


class RegressionResult:
    """Posterior draws with summaries and predictions in original coefficient units.

    The `fit` methods return this object. It can also be built from existing draws.

    Parameters
    ----------
    draws : array_like
        Finite draws of shape `(draw, coefficient)` or `(chain, draw, coefficient)`.
    family : {"linear", "logistic"}
        Regression family that produced the draws.
    noise_sd : float, optional
        Observation noise level, for linear regression only.

    Attributes
    ----------
    chain_draws : numpy.ndarray
        Copy of the draws with shape `(chain, draw, coefficient)`.
    draws : numpy.ndarray
        View of `chain_draws` with all chains pooled, of shape
        `(chain * draw, coefficient)`.
    family : str
        Regression family.
    noise_sd : float or None
        Observation noise level.

    Raises
    ------
    ValueError
        If the draws, family or noise level are invalid.

    Examples
    --------
    >>> from holmc import RegressionResult
    >>> result = RegressionResult([[0.0, 1.0], [0.0, 3.0]], family="linear", noise_sd=1.0)
    >>> print(result.predict([[1.0, 2.0]]))
    [4.]
    """

    def __init__(self, draws, *, family, noise_sd=None):
        """Validate the draws and store them by chain and pooled."""
        if family not in ("linear", "logistic"):
            raise ValueError("family must be 'linear' or 'logistic'.")

        if noise_sd is not None:
            if family != "linear":
                raise ValueError("noise_sd applies only to linear regression.")
            if not np.isfinite(noise_sd) or noise_sd <= 0:
                raise ValueError("noise_sd must be positive and finite.")

        draws = np.asarray(draws, dtype=float)
        if draws.ndim not in (2, 3) or min(draws.shape) == 0:
            raise ValueError(
                "draws must have shape (draw, coefficient) or (chain, draw, coefficient)."
            )
        if not np.isfinite(draws).all():
            raise ValueError("draws must contain only finite values.")

        if draws.ndim == 2:
            draws = draws[None, :, :]

        self.chain_draws = draws.copy()
        self.draws = self.chain_draws.reshape(-1, self.chain_draws.shape[-1])
        self.family = family
        self.noise_sd = noise_sd

    def _design_matrix(self, X_new):
        """Validate new rows against the number of fitted coefficients.

        Parameters
        ----------
        X_new : array_like
            Candidate matrix of shape `(m, d)`.

        Returns
        -------
        numpy.ndarray
            Finite floating-point matrix of shape `(m, d)`.

        Raises
        ------
        ValueError
            If the shape is wrong or an entry is not finite.
        """
        X_new = np.asarray(X_new, dtype=float)
        if X_new.ndim != 2 or X_new.shape[1] != self.draws.shape[1]:
            raise ValueError("X_new must have one column per fitted coefficient.")
        if not np.isfinite(X_new).all():
            raise ValueError("X_new must contain only finite values.")
        return X_new

    def predict(self, X_new):
        """Return the posterior mean response for each new row.

        Parameters
        ----------
        X_new : array_like
            Rows of shape `(m, d)` with the same columns and preprocessing as the fit.

        Returns
        -------
        numpy.ndarray
            Vector of shape `(m,)`. For logistic regression it holds the posterior mean
            probability of class 1, not a class label.

        Raises
        ------
        ValueError
            If `X_new` is invalid.
        """
        if self.family == "logistic":
            return self.predict_proba(X_new)[:, 1]
        return self._design_matrix(X_new) @ self.draws.mean(axis=0)

    def predict_proba(self, X_new):
        """Return logistic class probabilities in column order [0, 1].

        The probability is averaged over the posterior draws, not evaluated at the
        posterior mean of the coefficients.

        Parameters
        ----------
        X_new : array_like
            Rows of shape `(m, d)` with the same columns and preprocessing as the fit.

        Returns
        -------
        numpy.ndarray
            Matrix of shape `(m, 2)` whose rows sum to one.

        Raises
        ------
        ValueError
            If the result comes from a linear regression or `X_new` is invalid.
        """
        if self.family != "logistic":
            raise ValueError("predict_proba requires a logistic result.")

        logits = self._design_matrix(X_new) @ self.draws.T
        probability = expit(logits).mean(axis=1)
        return np.column_stack([1.0 - probability, probability])

    def sample_posterior_predictive(self, X_new, *, noise_sd=None, seed=None):
        """Simulate one outcome per pooled draw and new row.

        Linear outcomes include Gaussian observation noise. Logistic outcomes are 0 or 1.

        Parameters
        ----------
        X_new : array_like
            Rows of shape `(m, d)` with the same columns and preprocessing as the fit.
        noise_sd : float, optional
            Noise level for linear regression. The default is the level stored with the
            result. It is not accepted for logistic regression.
        seed : int or numpy.random.Generator, optional
            Seed passed to `numpy.random.default_rng`.

        Returns
        -------
        numpy.ndarray
            Simulated outcomes of shape `(n_draws, m)`, where `n_draws` counts the draws
            of all chains.

        Raises
        ------
        ValueError
            If `X_new` is invalid, or the noise level is missing, invalid or given for
            logistic regression.
        """
        X_new = self._design_matrix(X_new)
        rng = np.random.default_rng(seed)
        linear_predictor = self.draws @ X_new.T

        if self.family == "logistic":
            if noise_sd is not None:
                raise ValueError("noise_sd applies only to linear regression.")
            return rng.binomial(1, expit(linear_predictor))

        if noise_sd is None:
            noise_sd = self.noise_sd
        if noise_sd is None or not np.isfinite(noise_sd) or noise_sd <= 0:
            raise ValueError("Linear prediction requires a positive, finite noise_sd.")

        return linear_predictor + rng.normal(
            loc=0.0, scale=noise_sd, size=linear_predictor.shape
        )

    def summary(self, *, credible_mass=0.95, include_diagnostics=False):
        """Summarize each coefficient over the pooled draws.

        Parameters
        ----------
        credible_mass : float, default 0.95
            Posterior mass of the equal-tailed credible interval, between 0 and 1.
        include_diagnostics : bool, default False
            Add the convergence diagnostics from `holmc.diagnostics.chain_diagnostics`.
            This needs the `diagnostics` extra, at least two chains and at least four
            draws per chain.

        Returns
        -------
        dict of str to numpy.ndarray
            Arrays of shape `(d,)` under the keys `mean`, `sd`, `median`,
            `credible_lower` and `credible_upper`. With diagnostics the keys `rhat`,
            `ess_bulk`, `ess_tail` and `mcse_mean` are added.

        Raises
        ------
        ValueError
            If `credible_mass` is out of range or there are too few draws or chains.
        ImportError
            If diagnostics are requested without the `diagnostics` extra.

        Notes
        -----
        The summaries describe the draws. They do not correct for the bias of a fixed step
        size. Repeat the fit with a smaller step to assess it.
        """
        if not np.isfinite(credible_mass) or not 0 < credible_mass < 1:
            raise ValueError("credible_mass must be between 0 and 1.")
        if self.draws.shape[0] < 2:
            raise ValueError("At least two posterior draws are needed for a summary.")

        tail = (1.0 - credible_mass) / 2
        lower, upper = np.quantile(self.draws, [tail, 1.0 - tail], axis=0)

        summary = {
            "mean": self.draws.mean(axis=0),
            "sd": self.draws.std(axis=0, ddof=1),
            "median": np.median(self.draws, axis=0),
            "credible_lower": lower,
            "credible_upper": upper,
        }

        if include_diagnostics:
            from .diagnostics import chain_diagnostics

            summary.update(chain_diagnostics(self.chain_draws))

        return summary
