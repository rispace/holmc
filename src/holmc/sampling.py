"""Run Langevin chains and return draws in coefficient units."""

import numpy as np

from ._transitions import make_kernel
from ._validation import count, positive
from .kernels import make_klmc_step, ula_step


class Langevin:
    """Fixed-step sampler in scaled coordinates.

    Parameters
    ----------
    step_size : float
        Positive integration step, held fixed throughout the chain.
    order : int
        1 (ULA), 2 (KLMC), 3 or 4 (HOLMC).
    friction : float or None
        Default 2 for KLMC and 1 for HOLMC. ULA has no friction.
    velocity_init : {"zero", "normal"}
        Start with zero or independent standard Gaussian velocities.
    batch_size : int or None
        Experimental stochastic gradients. Draw a fresh uniform subset without
        replacement at each gradient round. The two quadrature points share a
        subset. None or the full number of observations gives the full gradient.
        The paper's convergence guarantees do not cover subsampling.
    """

    def __init__(
        self, step_size, order=1, *, friction=None, velocity_init="zero", batch_size=None
    ):
        self.step_size = positive(step_size, "step_size")
        self.order = count(order, "order")
        if self.order > 4:
            raise ValueError("order must be an integer from 1 through 4.")
        if friction is not None and order == 1:
            raise ValueError("ULA has no friction. Omit friction for order 1.")
        if friction is None and order > 1:
            friction = 2.0 if order == 2 else 1.0
        self.friction = None if friction is None else positive(friction, "friction")
        if velocity_init not in ("zero", "normal"):
            raise ValueError("velocity_init must be 'zero' or 'normal'.")
        self.velocity_init = velocity_init
        self.batch_size = None if batch_size is None else count(batch_size, "batch_size")

    def _gradient(self, target, rng):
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
            return target.batch_gradient(x, rng.choice(n, size, replace=False))

        return estimate

    def sample(self, target, *, draws, warmup=0, seed=None, initial_position=None):
        """Run one chain, discard warmup and return shape (draws, dimension)."""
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
        """Run independently seeded chains. Return shape (chains, draws, dimension)."""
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
