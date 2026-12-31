"""Run Langevin chains and return draws in coefficient units."""

import numpy as np

from ._transitions import make_kernel
from ._validation import count, dynamics, positive
from .kernels import make_klmc_step, ula_step


class Langevin:
    """Fixed-step Langevin sampler of order one to four.

    The sampler works in scaled coordinates `x = target.scale * theta` and returns draws
    of `theta`. It has no accept/reject step and does not adapt the step size, so the
    draws carry a discretization bias that shrinks with the step size.

    Parameters
    ----------
    step_size : float
        Positive integration step in scaled coordinates, held fixed throughout the chain.
    order : int, default 1
        1 for the unadjusted Langevin algorithm (ULA), 2 for kinetic Langevin Monte Carlo
        (KLMC), 3 or 4 for higher-order Langevin Monte Carlo (HOLMC).
    friction : float, optional
        Positive friction. The default is 2 for KLMC and 1 for HOLMC. Omit it for ULA,
        which has no friction.
    velocity_init : {"zero", "normal"}, default "zero"
        Start with zero or independent standard Gaussian velocities.
    batch_size : int, optional
        Experimental stochastic gradients. Draw a fresh uniform subset without
        replacement at each gradient round. The two quadrature points share a
        subset. None or the full number of observations gives the full gradient.
        Subsampling changes the dynamics and may increase stationary bias.

    Attributes
    ----------
    step_size, order, friction, velocity_init, batch_size
        The validated settings. `friction` holds the resolved default, or None for ULA.

    Raises
    ------
    ValueError
        If a setting is invalid.

    Notes
    -----
    Each step evaluates the gradient at 1, 1, 2 or 4 points for orders 1, 2, 3 or 4.
    Compare orders by gradient evaluations as well as by iterations.

    Examples
    --------
    >>> from holmc import Langevin, LinearRegressionTarget
    >>> target = LinearRegressionTarget([[1, -1], [1, 1]], [-1, 1])
    >>> sampler = Langevin(step_size=0.2, order=3)
    >>> sampler.friction
    1.0
    >>> sampler.sample(target, draws=500, warmup=100, seed=7).shape
    (500, 2)
    """

    def __init__(
        self, step_size, order=1, *, friction=None, velocity_init="zero", batch_size=None
    ):
        """Validate and store the sampler settings."""
        self.step_size = positive(step_size, "step_size")
        self.order, self.friction = dynamics(order, friction)
        if velocity_init not in ("zero", "normal"):
            raise ValueError("velocity_init must be 'zero' or 'normal'.")
        self.velocity_init = velocity_init
        self.batch_size = None if batch_size is None else count(batch_size, "batch_size")

    def _gradient(self, target, rng):
        """Return the full gradient or a mini-batch estimator for a target.

        Parameters
        ----------
        target : object
            Target described in `sample`.
        rng : numpy.random.Generator
            Source of the random subsets. It is shared with the noise draws.

        Returns
        -------
        callable
            Gradient in scaled coordinates. The estimator draws a new subset per call.

        Raises
        ------
        TypeError
            If `batch_size` is set and the target does not support mini-batches.
        ValueError
            If `batch_size` exceeds the number of observations.
        """
        size = self.batch_size
        if size is None:
            return target.gradient
        if not hasattr(target, "n_observations") or not callable(
            getattr(target, "batch_gradient", None)
        ):
            raise TypeError(
                "Mini-batching requires target.n_observations and target.batch_gradient(x, indices)."
            )
        n = count(target.n_observations, "n_observations")
        if size > n:
            raise ValueError("batch_size cannot exceed the number of observations.")
        if size == n:
            return target.gradient

        def estimate(x):
            """Estimate the gradient at all requested positions from one fresh subset."""
            return target.batch_gradient(x, rng.choice(n, size, replace=False))

        return estimate

    def sample(self, target, *, draws, warmup=0, seed=None, initial_position=None):
        """Run one chain and return its draws in the original units.

        Parameters
        ----------
        target : object
            Target with an integer `dimension`, a positive `scale` and a method
            `gradient(x)`. The gradient is that of the negative log density in scaled
            coordinates and must accept shapes `(d,)` and `(2, d)`. Mini-batches also need
            `n_observations` and `batch_gradient(x, indices)`.
        draws : int
            Number of draws to keep.
        warmup : int, default 0
            Number of initial steps to discard. No tuning happens during warmup.
        seed : int, numpy.random.SeedSequence or numpy.random.Generator, optional
            Seed passed to `numpy.random.default_rng`.
        initial_position : array_like, optional
            Starting point of shape `(d,)` in the original units. The default is zero.

        Returns
        -------
        numpy.ndarray
            Draws of shape `(draws, d)`.

        Raises
        ------
        ValueError
            If a count, the starting point or the target metadata is invalid.
        TypeError
            If mini-batches are requested and the target does not support them.
        FloatingPointError
            If the state becomes nonfinite, usually because the step size is too large.
        """
        draws = count(draws, "draws")
        warmup = count(warmup, "warmup", 0)
        d = count(target.dimension, "target.dimension")
        scale = positive(target.scale, "target.scale")
        start = (
            np.zeros(d)
            if initial_position is None
            else np.asarray(initial_position, dtype=float)
        )
        if start.shape != (d,) or not np.isfinite(start).all():
            raise ValueError("initial_position must have one finite value per coefficient.")
        rng = np.random.default_rng(seed)
        gradient = self._gradient(target, rng)
        state = np.zeros((self.order, d))
        state[0] = scale * start
        if self.order > 1 and self.velocity_init == "normal":
            state[1:] = rng.standard_normal((self.order - 1, d))
        if self.order == 2:
            kinetic = make_klmc_step(self.step_size, self.friction)
        elif self.order >= 3:
            advance = make_kernel(self.order, self.step_size, self.friction).bind_gradient(
                gradient
            )

        samples = np.empty((draws, d))
        for k in range(draws + warmup):
            normal = rng.standard_normal(state.shape)
            if self.order == 1:
                state[0] = ula_step(state[0], gradient, self.step_size, normal[0])
            elif self.order == 2:
                state[0], state[1] = kinetic(state[0], state[1], gradient, normal)
            else:
                state = advance(state, normal)
            if not np.isfinite(state).all():
                raise FloatingPointError(
                    f"Nonfinite state at step {k + 1}. Check the gradient and reduce step_size."
                )
            if k >= warmup:
                samples[k - warmup] = state[0] / scale
        return samples

    def sample_chains(
        self, target, *, chains, draws, warmup=0, seed=None, initial_positions=None
    ):
        """Run several chains with independent random streams, one after another.

        Parameters
        ----------
        target : object
            Target described in `sample`.
        chains : int
            Number of chains.
        draws : int
            Number of draws to keep per chain.
        warmup : int, default 0
            Number of initial steps to discard per chain.
        seed : int, optional
            Seed for `numpy.random.SeedSequence`, which spawns one stream per chain. A
            one-chain call therefore differs from `sample` with the same seed.
        initial_positions : array_like, optional
            Starting points of shape `(chains, d)` in the original units. By default every
            chain starts at zero. Use dispersed starts to make R-hat informative.

        Returns
        -------
        numpy.ndarray
            Draws of shape `(chains, draws, d)`.

        Raises
        ------
        ValueError
            If a count or the array of starting points is invalid.
        TypeError
            If mini-batches are requested and the target does not support them.
        FloatingPointError
            If the state of a chain becomes nonfinite.
        """
        chains = count(chains, "chains")
        if initial_positions is None:
            starts = [None] * chains
        else:
            starts = np.asarray(initial_positions, dtype=float)
            if starts.shape != (chains, target.dimension) or not np.isfinite(starts).all():
                raise ValueError(
                    "initial_positions must be finite with shape (chains, dimension)."
                )
        seeds = np.random.SeedSequence(seed).spawn(chains)
        return np.stack(
            [
                self.sample(
                    target, draws=draws, warmup=warmup, seed=key, initial_position=start
                )
                for key, start in zip(seeds, starts)
            ]
        )
