import numpy as np
import pytest

from holmc.kernels import (
    make_holmc3_step,
    make_holmc4_step,
    make_klmc_step,
    ula_step,
)
from holmc.linear import LinearRegressionTarget
from holmc.sampling import Langevin


@pytest.mark.parametrize("order", [1, 2, 3, 4])
def test_first_retained_draw_matches_two_kernel_steps(order):
    X = np.array([[1.0, -1.0], [1.0, 0.0], [1.0, 1.0]])
    y = np.array([-1.0, 1.0, 3.0])
    target = LinearRegressionTarget(X, y)
    h, seed = 0.2, 42

    sampler = Langevin(step_size=h, order=order)
    draws = sampler.sample(target, draws=1, warmup=1, seed=seed)

    rng = np.random.default_rng(seed)
    d = target.dimension
    position = np.zeros(d)

    if order == 1:
        for _ in range(2):
            position = ula_step(
                position, target.gradient, h, rng.standard_normal(d)
            )
    elif order == 2:
        step = make_klmc_step(h)
        velocity = np.zeros(d)
        for _ in range(2):
            position, velocity = step(
                position, velocity, target.gradient, rng.standard_normal((2, d))
            )
    else:
        make_step = make_holmc3_step if order == 3 else make_holmc4_step
        step = make_step(h)
        state = np.zeros((order, d))
        for _ in range(2):
            state = step(state, target.gradient, rng.standard_normal(state.shape))
        position = state[0]

    assert draws.shape == (1, d)
    np.testing.assert_allclose(draws[0], position / target.scale)