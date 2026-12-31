"""Single-step Langevin updates for custom simulation loops.

All functions work in scaled coordinates `x = scale * theta`, where `theta` is the
original parameter and `scale` is the square root of a Lipschitz constant of the
gradient of the negative log density `U`. The matching gradient is
`grad U(x / scale) / scale`. The regression targets provide both quantities.

`make_kernel` gives one interface for all four orders. The other functions are
separate updates for a single order.
"""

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

    Parameters
    ----------
    order : int
        1 for the unadjusted Langevin algorithm (ULA), 2 for kinetic Langevin Monte
        Carlo (KLMC), 3 or 4 for higher-order Langevin Monte Carlo (HOLMC).
    step_size : float
        Positive step size in scaled coordinates.
    friction : float, optional
        Positive friction. The default is 2 for order 2 and 1 for orders 3 and 4.
        Omit it for order 1.

    Returns
    -------
    Kernel
        Transition matrices owned by the caller. Use `Kernel.bind_gradient` to get
        an update function and `Kernel.modes` for exact Gaussian transitions.

    Raises
    ------
    ValueError
        If the order, step size or friction is invalid.

    Examples
    --------
    Take 100 steps for a standard Gaussian target in three dimensions.

    >>> import numpy as np
    >>> from holmc.kernels import make_kernel
    >>> rng = np.random.default_rng(42)
    >>> kernel = make_kernel(order=4, step_size=0.2)
    >>> advance = kernel.bind_gradient(lambda x: x)
    >>> state = np.zeros((kernel.order, 3))
    >>> for _ in range(100):
    ...     state = advance(state, rng.standard_normal(state.shape))
    >>> state[0].shape
    (3,)
    """
    order, friction = dynamics(order, friction)
    step_size = positive(step_size, "step_size")
    # Each caller owns the returned arrays. The sampler's cached factors stay private.
    return deepcopy(_make_kernel(order, step_size, 1.0 if friction is None else friction))


def ula_step(position, gradient, step_size, noise):
    """Advance one step of the unadjusted Langevin algorithm (order 1).

    The update is
    `position - step_size * gradient(position) + sqrt(2 * step_size) * noise`.

    Parameters
    ----------
    position : numpy.ndarray
        Current scaled position of shape `(d,)`.
    gradient : callable
        Gradient of the negative log density in scaled coordinates.
    step_size : float
        Positive step size. This function does not validate it.
    noise : numpy.ndarray
        Independent standard normals with the shape of `position`.

    Returns
    -------
    numpy.ndarray
        Next scaled position.
    """
    return position - step_size * gradient(position) + np.sqrt(2.0 * step_size) * noise


def make_klmc_step(step_size, friction=2.0):
    """Prepare a kinetic Langevin step (order 2) in closed form.

    The gradient is frozen at the current position, and the remaining linear system is
    solved exactly, as in Cheng et al. (2018). Position and velocity noise are
    correlated.

    Parameters
    ----------
    step_size : float
        Positive step size in scaled coordinates.
    friction : float, default 2.0
        Positive friction. The default is the value used by Cheng et al. (2018).

    Returns
    -------
    callable
        Function `step(position, velocity, gradient, noise)` that returns the next
        position and the next velocity. `noise` has shape `(2, d)` and holds
        independent standard normals.

    Raises
    ------
    ValueError
        If `step_size` or `friction` is not positive and finite.

    Notes
    -----
    `make_kernel(2, step_size, friction)` describes the same transition with a different
    factor of the noise covariance. The two can produce different trajectories from the
    same normals when the signs of the factors differ.

    References
    ----------
    Cheng, X., Chatterji, N. S., Bartlett, P. L. and Jordan, M. I. (2018).
    Underdamped Langevin MCMC: A non-asymptotic analysis. Proceedings of the 31st
    Conference on Learning Theory, PMLR 75, 300-323.
    """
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
    """Prepare the shared splitting matrices for orders 3 and 4.

    Parameters
    ----------
    order : int
        3 or 4.
    step_size : float
        Positive step size in scaled coordinates.
    friction : float
        Positive friction.

    Returns
    -------
    callable
        Function `step(state, gradient, noise)` that returns the next state.

    Raises
    ------
    ValueError
        If `step_size` or `friction` is not positive and finite.
    """
    if not np.isfinite(step_size) or step_size <= 0:
        raise ValueError("step_size must be positive and finite.")
    if not np.isfinite(friction) or friction <= 0:
        raise ValueError("friction must be positive and finite.")

    kernel = make_kernel(order, step_size, friction)

    def step(state, gradient, noise):
        """Advance a state of shape (order, d) with standard normals of the same shape."""
        return kernel.bind_gradient(gradient)(state, noise)

    return step


def make_holmc3_step(step_size, friction=1.0):
    """Prepare one third-order HOLMC step.

    Each step evaluates the gradient at two points in one call.

    Parameters
    ----------
    step_size : float
        Positive step size in scaled coordinates.
    friction : float, default 1.0
        Positive friction, shared by all velocity couplings.

    Returns
    -------
    callable
        Function `step(state, gradient, noise)` that returns the next state. `state`
        and `noise` have shape `(3, d)`, with the scaled position in row 0 of
        `state` and independent standard normals in `noise`. The gradient receives
        and returns arrays of shape `(2, d)`.

    Raises
    ------
    ValueError
        If `step_size` or `friction` is not positive and finite.
    """
    return _make_holmc_step(3, step_size, friction)


def make_holmc4_step(step_size, friction=1.0):
    """Prepare one fourth-order HOLMC step.

    Each step evaluates the gradient at four points in two successive calls.

    Parameters
    ----------
    step_size : float
        Positive step size in scaled coordinates.
    friction : float, default 1.0
        Positive friction, shared by all velocity couplings.

    Returns
    -------
    callable
        Function `step(state, gradient, noise)` that returns the next state. `state`
        and `noise` have shape `(4, d)`, with the scaled position in row 0 of
        `state` and independent standard normals in `noise`. The gradient receives
        and returns arrays of shape `(2, d)`.

    Raises
    ------
    ValueError
        If `step_size` or `friction` is not positive and finite.
    """
    return _make_holmc_step(4, step_size, friction)
