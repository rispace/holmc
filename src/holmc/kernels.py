import numpy as np

from ._transitions import make_kernel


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

    # The same matrices drive the exact Gaussian diagnostic and the public sampler.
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
