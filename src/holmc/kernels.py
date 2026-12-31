import numpy as np
from scipy.linalg import expm


def ula_step(position, gradient, step_size, noise):
    """Advance one order-1 Langevin step in scaled coordinates."""
    return (
        position
        - step_size * gradient(position)
        + np.sqrt(2.0 * step_size) * noise
    )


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
        var_x = h**2 * z * (
            2 / 3 - z / 2 + 7 * z**2 / 30 - z**3 / 12 + 31 * z**4 / 1260
        )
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

    p = order
    h = step_size
    gamma = friction

    drift = np.zeros((p, p))
    drift[0, 1] = 1
    drift[-1, -1] = -gamma
    coupling = np.zeros_like(drift)
    for i in range(2, p):
        drift[i, i - 1] = -gamma
        coupling[i - 1, i] = gamma

    generator = np.zeros((p * p, p * p))
    forcing = np.zeros(p * p)
    for stage in range(1, p):
        start = stage * p
        rows = slice(start, start + p)
        generator[rows, rows] = drift
        generator[rows, start - p:start] = coupling
        forcing[start + p - 1] = np.sqrt(2 * gamma)
    generator[p + 1, 2] = 0  # Freeze the first velocity in stage 1.

    initial = np.tile(np.eye(p), (p, 1))
    transport = expm(h * generator)[-p:] @ initial

    times = h * (1 + np.array([-1.0, 1.0]) / np.sqrt(3)) / 2
    endpoint_maps = [expm((h - t) * generator)[-p:] for t in times]
    gradient_weights = [
        -h / 2 * np.column_stack([
            matrix[:, stage * p + 1] for matrix in endpoint_maps
        ])
        for stage in range(2, p)
    ]

    # One Brownian driver enters every splitting stage.
    nodes, weights = np.polynomial.legendre.leggauss(16)
    noise_columns = []
    for node, weight in zip(nodes, weights):
        time = h * (node + 1) / 2
        response = expm(time * generator)[-p:] @ forcing
        noise_columns.append(np.sqrt(h * weight / 2) * response)
    noise_factor = np.linalg.qr(np.column_stack(noise_columns).T, mode="r").T

    def first_positions(state):
        return state[0] + times[:, None] * state[1]

    if p == 3:
        def step(state, gradient, noise):
            first_gradients = gradient(first_positions(state))
            return (
                transport @ state
                + gradient_weights[0] @ first_gradients
                + noise_factor @ noise
            )

        return step

    # Integrals of the two Lagrange basis functions against (t_i - s).
    other = times[::-1]
    interpolation = (
        times[:, None]**3 / 6 - other * times[:, None]**2 / 2
    ) / (times - other)
    quadratic = (gamma * times**2 / 2)[:, None]
    cubic = (gamma**2 * times**3 / 6)[:, None]

    def step(state, gradient, noise):
        positions = first_positions(state)
        first_gradients = gradient(positions)
        refined_positions = (
            positions
            + quadratic * state[2]
            + cubic * (state[3] - state[1])
            - interpolation @ first_gradients
        )
        second_gradients = gradient(refined_positions)
        return (
            transport @ state
            + gradient_weights[0] @ first_gradients
            + gradient_weights[1] @ second_gradients
            + noise_factor @ noise
        )

    return step


def make_holmc3_step(step_size, friction=1.0):
    """Prepare one third-order HOLMC step."""
    return _make_holmc_step(3, step_size, friction)


def make_holmc4_step(step_size, friction=1.0):
    """Prepare one fourth-order HOLMC step."""
    return _make_holmc_step(4, step_size, friction)