"""Run Langevin chains and return draws in coefficient units."""

from numbers import Integral

import numpy as np

from .kernels import (
    make_holmc3_step,
    make_holmc4_step,
    make_klmc_step,
    ula_step,
)


class Langevin:
    """Run a single chain using one of the four Langevin dynamics orders."""

    def __init__(self, step_size, order=1):
        if not np.isfinite(step_size) or step_size <= 0:
            raise ValueError("step_size must be positive and finite.")
        if isinstance(order, bool) or not isinstance(order, Integral):
            raise ValueError("order must be an integer from 1 through 4.")
        if order not in (1, 2, 3, 4):
            raise ValueError("order must be an integer from 1 through 4.")

        self.step_size = step_size
        self.order = order

    def sample(
            self, target, *, draws, warmup=0, seed=None,
            initial_position=None
        ):
        """Discard warmup and return an array of shape (draws, dimension)."""
        if isinstance(draws, bool) or not isinstance(draws, Integral) or draws < 1:
            raise ValueError("draws must be a positive integer.")
        if isinstance(warmup, bool) or not isinstance(warmup, Integral) or warmup < 0:
            raise ValueError("warmup must be a nonnegative integer.")

        rng = np.random.default_rng(seed)
        dimension = target.dimension
        if initial_position is None:
            position = np.zeros(dimension)
        else:
            initial_position = np.asarray(initial_position, dtype=float)
            if initial_position.shape != (dimension,):
                raise ValueError("initial_position must have one value per coefficient.")
            if not np.isfinite(initial_position).all():
                raise ValueError("initial_position must contain only finite values.")
            position = target.scale * initial_position
        samples = np.empty((draws, dimension))

        if self.order == 2:
            velocity = np.zeros(dimension)
            klmc_step = make_klmc_step(self.step_size)
        elif self.order in (3, 4):
            state = np.zeros((self.order, dimension))
            state[0] = position
            make_step = make_holmc3_step if self.order == 3 else make_holmc4_step
            holmc_step = make_step(self.step_size)

        for iteration in range(warmup + draws):
            if self.order == 1:
                noise = rng.standard_normal(dimension)
                position = ula_step(
                    position, target.gradient, self.step_size, noise
                )
            elif self.order == 2:
                noise = rng.standard_normal((2, dimension))
                position, velocity = klmc_step(
                    position, velocity, target.gradient, noise
                )
            else:
                noise = rng.standard_normal(state.shape)
                state = holmc_step(state, target.gradient, noise)
                position = state[0]

            if iteration >= warmup:
                samples[iteration - warmup] = position / target.scale

        return samples


    def sample_chains(
        self, target, *, chains, draws, warmup=0, seed=None,
        initial_positions=None,
    ):
        """Run chains with optional starting coefficients of shape (chains, d)."""
        if isinstance(chains, bool) or not isinstance(chains, Integral) or chains < 1:
            raise ValueError("chains must be a positive integer.")

        if initial_positions is None:
            starts = [None] * chains
        else:
            starts = np.asarray(initial_positions, dtype=float)
            if starts.shape != (chains, target.dimension):
                raise ValueError("initial_positions must have shape (chains, dimension).")
            if not np.isfinite(starts).all():
                raise ValueError("initial_positions must contain only finite values.")

        chain_seeds = np.random.SeedSequence(seed).spawn(chains)
        return np.stack([
            self.sample(
                target,
                draws=draws,
                warmup=warmup,
                seed=chain_seed,
                initial_position=start,
            )
            for start, chain_seed in zip(starts, chain_seeds)
        ], axis=0)