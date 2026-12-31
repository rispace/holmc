"""Public single-step Langevin updates for custom simulation loops."""

from copy import deepcopy

import numpy as np

from ._transitions import Kernel
from ._transitions import make_kernel as _make_kernel
from ._validation import dynamics, positive

__all__ = [
    "Kernel",
    "make_holmc3_step",
    "make_holmc4_step",
    "make_kernel",
    "make_klmc_step",
    "ula_step",
]


def make_kernel(order, step_size, friction=None) -> Kernel:
    """Prepare a fixed-step transition for order 1, 2, 3 or 4.

    Friction defaults to 2 for order 2 and 1 for orders 3 and 4.
    Omit friction for order 1. Bind a scaled gradient with
    `advance = kernel.bind_gradient(gradient)`. Each call to
    `advance(state, normal)` takes two arrays of shape (order, dimension)
    and returns the new state. The first row holds the scaled position.
    Supply fresh independent standard normals in every entry of normal.

    For a Gaussian target, kernel.modes(values) returns the mean transitions
    in the scaled precision eigenbasis. The innovation covariance for each
    coordinate is kernel.noise @ kernel.noise.T.
    """
    order, friction = dynamics(order, friction)
    step_size = positive(step_size, "step_size")
    # Each caller owns the returned arrays. The sampler's cached factors stay private.
    return deepcopy(_make_kernel(order, step_size, 1.0 if friction is None else friction))


def ula_step(position, gradient, step_size, noise):
    """Advance one order-1 Langevin step in scaled coordinates."""
    return position - step_size * gradient(position) + np.sqrt(2.0 * step_size) * noise


def make_klmc_step(step_size, friction=2.0):
    """Prepare a Cheng-style KLMC transition in scaled coordinates."""
    if not np.isfinite(step_size) or step_size <= 0:
        raise ValueError("step_size must be positive and finite.")
    if not np.isfinite(friction) or friction <= 0:
        raise ValueError("friction must be positive and finite.")

    h = step_size
    gamma = friction
    z = gamma * h
    decay = np.exp(-z)
    q = -np.expm1(-z)
    a = q / gamma

    if z < 0.01:
        # Evaluate the closed forms by series to avoid cancellation near zero.
        b = h**2 * (1 / 2 - z / 6 + z**2 / 24 - z**3 / 120 + z**4 / 720)
        var_x = h**2 * z * (2 / 3 - z / 2 + 7 * z**2 / 30 - z**3 / 12 + 31 * z**4 / 1260)
    else:
        b = (h - a) / gamma
        var_x = (2 * z - 2 * q - q**2) / gamma**2

    var_v = -np.expm1(-2 * z)
    cov_xv = q**2 / gamma
    noise_factor = np.linalg.cholesky([[var_x, cov_xv], [cov_xv, var_v]])

    def step(position, velocity, gradient, noise):
        """Advance using independent standard normals of shape (2, d)."""
        force = gradient(position)
        position_noise, velocity_noise = noise_factor @ noise
        next_position = position + a * velocity - b * force + position_noise
        next_velocity = decay * velocity - a * force + velocity_noise
        return next_position, next_velocity

    return step


def _make_holmc_step(order, step_size, friction):
    """Prepare the shared splitting matrices for orders 3 and 4."""
    if not np.isfinite(step_size) or step_size <= 0:
        raise ValueError("step_size must be positive and finite.")
    if not np.isfinite(friction) or friction <= 0:
        raise ValueError("friction must be positive and finite.")

    kernel = make_kernel(order, step_size, friction)

    def step(state, gradient, noise):
        return kernel.bind_gradient(gradient)(state, noise)

    return step


def make_holmc3_step(step_size, friction=1.0):
    """Prepare one third-order HOLMC step."""
    return _make_holmc_step(3, step_size, friction)


def make_holmc4_step(step_size, friction=1.0):
    """Prepare one fourth-order HOLMC step."""
    return _make_holmc_step(4, step_size, friction)
