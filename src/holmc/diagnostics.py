"""Convergence diagnostics for multiple chains, computed with ArviZ."""

import numpy as np


def chain_diagnostics(chain_draws):
    """Return one value per coefficient for each convergence diagnostic.

    Parameters
    ----------
    chain_draws : array_like
        Finite draws of shape `(chain, draw, coefficient)` with at least two chains and
        four draws per chain.

    Returns
    -------
    dict of str to numpy.ndarray
        Arrays of shape `(coefficient,)` under these keys.

        * `rhat`: rank-normalized R-hat. Values near one indicate agreement.
        * `ess_bulk`: effective sample size for the center of the distribution.
        * `ess_tail`: smaller of the effective sample sizes for the 5% and 95%
          quantiles.
        * `mcse_mean`: Monte Carlo standard error of the mean.

    Raises
    ------
    ValueError
        If the draws have the wrong shape, too few chains or draws, or nonfinite
        entries.
    ImportError
        If the optional dependency `arviz-stats` is not installed.

    Notes
    -----
    These diagnostics compare the chains with each other, not with the target. They
    cannot detect the bias of a fixed step size.
    """
    draws = np.asarray(chain_draws, dtype=float)
    if draws.ndim != 3 or draws.shape[2] == 0:
        raise ValueError("chain_draws must have shape (chain, draw, coefficient).")
    if draws.shape[0] < 2 or draws.shape[1] < 4:
        raise ValueError("Diagnostics require at least two chains and four draws per chain.")
    if not np.isfinite(draws).all():
        raise ValueError("chain_draws must contain only finite values.")

    try:
        from arviz_stats.base import array_stats
    except ImportError as exc:
        raise ImportError("Install holmc[diagnostics] to compute chain diagnostics.") from exc

    axes = {"chain_axis": 0, "draw_axis": 1}
    return {
        "rhat": array_stats.rhat(draws, method="rank", **axes),
        "ess_bulk": array_stats.ess(draws, method="bulk", **axes),
        "ess_tail": array_stats.ess(draws, method="tail", prob=0.05, **axes),
        "mcse_mean": array_stats.mcse(draws, method="mean", **axes),
    }
