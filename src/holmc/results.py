import numpy as np
from scipy.special import expit


class RegressionResult:
    """Predictions from posterior draws in original coefficient units."""

    def __init__(self, draws, *, family, noise_sd=None):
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
                "draws must have shape (draw, coefficient) "
                "or (chain, draw, coefficient)."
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
        X_new = np.asarray(X_new, dtype=float)
        if X_new.ndim != 2 or X_new.shape[1] != self.draws.shape[1]:
            raise ValueError("X_new must have one column per fitted coefficient.")
        if not np.isfinite(X_new).all():
            raise ValueError("X_new must contain only finite values.")
        return X_new

    def predict(self, X_new):
        """Return the posterior mean response for each new row."""
        if self.family == "logistic":
            return self.predict_proba(X_new)[:, 1]
        return self._design_matrix(X_new) @ self.draws.mean(axis=0)

    def predict_proba(self, X_new):
        """Return logistic class probabilities in column order [0, 1]."""
        if self.family != "logistic":
            raise ValueError("predict_proba requires a logistic result.")

        logits = self._design_matrix(X_new) @ self.draws.T
        probability = expit(logits).mean(axis=1)
        return np.column_stack([1.0 - probability, probability])

    def sample_posterior_predictive(self, X_new, *, noise_sd=None, seed=None):
        """Simulate outcomes with shape (n_draws, n_new_rows)."""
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
        """Return a dictionary with one value per coefficient in each column."""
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