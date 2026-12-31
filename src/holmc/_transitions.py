"""Transition matrices for Langevin dynamics in scaled coordinates.

One step of order two, three or four has the form

    S_next = R S + W_1 G + W_2 H + D E,

where the rows of `S` are the scaled position and the velocities, `G` and `H`
hold gradient evaluations, and `E` holds independent standard normals. Orders two
and three have no `H` term. This module computes `R`, `W_1`, `W_2` and `D` once per
order, step size and friction. They do not depend on the dimension or the target.

This module is private. Use `holmc.kernels` for custom loops.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.linalg import expm


def _noise_factor(generator, forcing, order, step, nodes):
    """Factor the covariance of the Gaussian noise added in one step.

    The covariance is the integral over `[0, step]` of `k(z) k(z)^T`, where
    `k(z)` is the last `order` entries of `expm(z * generator) @ forcing`. A
    Gauss-Legendre rule with positive weights writes it as a Gram matrix. The QR
    factorization of the weighted kernels avoids squaring the condition number.

    Parameters
    ----------
    generator : numpy.ndarray
        Square drift matrix of the linear system.
    forcing : numpy.ndarray
        Vector that multiplies the scalar Brownian increment.
    order : int
        Number of trailing entries to keep, one per position or velocity row.
    step : float
        Step size in scaled coordinates.
    nodes : int
        Number of Gauss-Legendre nodes. It must be at least `order`.

    Returns
    -------
    numpy.ndarray
        Lower triangular matrix `D` of shape `(order, order)` such that `D @ D.T`
        approximates the covariance. Diagonal entries can be negative.
    """
    points, weights = np.polynomial.legendre.leggauss(nodes)
    columns = []
    for point, weight in zip(points, weights):
        z = step * (point + 1) / 2
        kernel = expm(z * generator)[-order:] @ forcing
        columns.append(np.sqrt(step * weight / 2) * kernel)
    # QR of the transposed weighted kernels avoids squaring the condition number.
    return np.linalg.qr(np.column_stack(columns).T, mode="r").T


def _split_matrices(order, step, gamma, noise_nodes):
    """Build the splitting-scheme matrices for order three or four.

    The scheme runs `order - 1` stages over the same time interval. Each stage takes
    its forward velocity coupling from the previous stage, and all stages share one
    Brownian path. Stacking the stages after a constant block of initial values gives
    one linear system, which is solved with matrix exponentials.

    Parameters
    ----------
    order : int
        Order of the dynamics, 3 or 4.
    step : float
        Step size in scaled coordinates.
    gamma : float
        Friction, shared by all velocity couplings.
    noise_nodes : int
        Number of quadrature nodes for the noise covariance. The gradient integral
        always uses two nodes.

    Returns
    -------
    times : numpy.ndarray
        The two Gauss-Legendre nodes on `[0, step]`, shape `(2,)`.
    transport : numpy.ndarray
        Final-stage response to the initial state without a gradient or noise,
        shape `(order, order)`.
    noise : numpy.ndarray
        Noise factor of shape `(order, order)`.
    weights : list of numpy.ndarray
        `order - 2` matrices of shape `(order, 2)`. Each maps the gradients at the
        two nodes to the final state, with the minus sign included.
    """
    p = order
    drift = np.zeros((p, p))
    drift[0, 1] = 1
    drift[-1, -1] = -gamma
    coupling = np.zeros_like(drift)
    for i in range(2, p):
        drift[i, i - 1] = -gamma
        coupling[i - 1, i] = gamma
    generator = np.zeros((p * p, p * p))
    forcing = np.zeros(p * p)
    for j in range(1, p):
        start = j * p
        rows = slice(start, start + p)
        generator[rows, rows] = drift
        generator[rows, start - p : start] = coupling
        # All stages share the same Brownian increment.
        forcing[start + p - 1] = np.sqrt(2 * gamma)
    generator[p + 1, 2] = 0  # Stage 1 freezes v_1.
    initial = np.tile(np.eye(p), (p, 1))
    transport = expm(step * generator)[-p:] @ initial
    noise = _noise_factor(generator, forcing, p, step, noise_nodes)

    # The mean uses two Gauss-Legendre nodes, independently of noise_nodes.
    times = step * (1 + np.array([-1, 1]) / np.sqrt(3)) / 2
    endpoints = [expm((step - t) * generator)[-p:] for t in times]
    weights = []
    for j in range(2, p):
        weights.append(-step / 2 * np.column_stack([m[:, j * p + 1] for m in endpoints]))
    return times, transport, noise, weights


@dataclass(frozen=True)
class Kernel:
    """Precomputed matrices for one fixed-step Langevin update.

    Create a kernel with `holmc.kernels.make_kernel`. The matrices do not depend on
    the dimension `d` or on the target. States have shape `(order, d)`. Row 0 is the
    scaled position and the other rows are velocities.

    Attributes
    ----------
    order : int
        Order of the dynamics, from 1 to 4.
    step : float
        Step size in scaled coordinates.
    transport : numpy.ndarray
        Matrix of shape `(order, order)` applied to the current state.
    noise : numpy.ndarray
        Factor `D` of shape `(order, order)`. For each coordinate the noise added
        in one step has covariance `D @ D.T`.
    weights : tuple of numpy.ndarray
        Matrices applied to the gradient rows, with the minus sign included. The
        tuple is empty for order 1. It holds one `(2, 1)` matrix for order 2, one
        `(3, 2)` matrix for order 3 and two `(4, 2)` matrices for order 4.
    first : numpy.ndarray or None
        Matrix of shape `(2, order)` that maps the state to the first pair of
        gradient points. Used by orders 3 and 4.
    second : numpy.ndarray or None
        Matrix of shape `(2, 4)` that gives the gradient-free part of the refined
        pair. Used by order 4.
    interpolation : numpy.ndarray or None
        Matrix of shape `(2, 2)` that applies the first gradient pair to the
        refined positions. Used by order 4.
    """

    order: int
    step: float
    transport: np.ndarray
    noise: np.ndarray
    weights: tuple
    first: np.ndarray | None = None
    second: np.ndarray | None = None
    interpolation: np.ndarray | None = None

    def bind(self, precision, linear):
        """Bind the affine gradient of a Gaussian target.

        The gradient is `x @ precision - linear` in scaled coordinates.

        Parameters
        ----------
        precision : numpy.ndarray
            Symmetric scaled precision matrix of shape `(d, d)`.
        linear : numpy.ndarray
            Scaled linear term of shape `(d,)`.

        Returns
        -------
        callable
            Function `advance(state, normal)`, as described in `bind_gradient`.
        """

        def gradient(x):
            """Return the affine gradient at one position or at each position row."""
            return x @ precision - linear

        return self.bind_gradient(gradient)

    def bind_gradient(self, gradient):
        """Bind a gradient and return a single-step update function.

        Parameters
        ----------
        gradient : callable
            Gradient of the negative log density in scaled coordinates. It must return
            an array with the shape of its input. Orders 1 and 2 call it with shape
            `(d,)`. Orders 3 and 4 call it with shape `(2, d)`, one position per row.

        Returns
        -------
        callable
            Function `advance(state, normal)` that returns the next state. Both arguments
            have shape `(order, d)`, and `normal` must hold fresh independent standard
            normals. The inputs are not modified.

        Notes
        -----
        Each call to `advance` evaluates the gradient at 1, 1, 2 or 4 points for
        orders 1, 2, 3 or 4. Order 4 uses two successive calls with two points each. Several
        chains can be packed along the last axis if `gradient` handles that layout.

        Examples
        --------
        >>> import numpy as np
        >>> from holmc.kernels import make_kernel
        >>> advance = make_kernel(order=3, step_size=0.2).bind_gradient(lambda x: x)
        >>> state = np.zeros((3, 5))
        >>> advance(state, np.random.default_rng(0).standard_normal((3, 5))).shape
        (3, 5)
        """
        h, r, l = self.step, self.transport, self.noise
        if self.order == 1:
            amplitude = l[0, 0]

            def ula(state, normal):
                """Take one order 1 step with one gradient evaluation."""
                force = gradient(state[0])
                return state - h * force + amplitude * normal

            return ula

        w = self.weights[0]
        if self.order == 2:

            def kinetic(state, normal):
                """Take one order 2 step with the gradient frozen at the current position."""
                force = gradient(state[0])
                return r @ state + w * force + l @ normal

            return kinetic

        first = self.first
        if self.order == 3:

            def third(state, normal):
                """Take one order 3 step with one pair of gradient evaluations."""
                g1 = gradient(first @ state)
                return r @ state + w @ g1 + l @ normal

            return third

        second, interpolation, w2 = self.second, self.interpolation, self.weights[1]

        def fourth(state, normal):
            """Take one order 4 step, using the first gradient pair to refine the second."""
            g1 = gradient(first @ state)
            positions = second @ state - interpolation @ g1
            g2 = gradient(positions)
            return r @ state + w @ g1 + w2 @ g2 + l @ normal

        return fourth

    def modes(self, eigenvalues):
        """Return the mean transition matrix for each eigenvalue of a Gaussian target.

        For a Gaussian target the update decouples in the eigenbasis of the precision.
        Together with the noise covariance `noise @ noise.T`, these matrices propagate
        exact means and covariances of the chain without simulation.

        Parameters
        ----------
        eigenvalues : array_like
            Vector of `m` positive eigenvalues of the scaled precision matrix.

        Returns
        -------
        numpy.ndarray
            Array of shape `(m, order, order)`. Entry `i` maps the centered state along
            eigenvector `i` to its conditional mean after one step.

        Raises
        ------
        ValueError
            If the input is not a nonempty vector of positive, finite numbers.
        """
        eigenvalues = np.asarray(eigenvalues, dtype=float)
        if (
            eigenvalues.ndim != 1
            or not eigenvalues.size
            or not np.isfinite(eigenvalues).all()
            or np.any(eigenvalues <= 0)
        ):
            raise ValueError("Expected a vector of positive, finite precision eigenvalues.")
        lam = eigenvalues[:, None, None]
        if self.order == 1:
            return 1 - self.step * lam
        if self.order == 2:
            return self.transport + self.weights[0] @ (lam * np.array([[1.0, 0.0]]))
        g1 = lam * self.first
        matrix = self.transport + self.weights[0] @ g1
        if self.order == 4:
            g2 = lam * (self.second - self.interpolation @ g1)
            matrix += self.weights[1] @ g2
        return matrix


@lru_cache(maxsize=128)
def make_kernel(order, step, gamma=1.0, noise_nodes=16):
    """Compute and cache the update matrices for one order, step size and friction.

    Parameters
    ----------
    order : int
        Order of the dynamics, from 1 to 4.
    step : float
        Positive step size in scaled coordinates.
    gamma : float, default 1.0
        Positive friction, shared by all velocity couplings. Order 1 ignores it.
    noise_nodes : int, default 16
        Number of quadrature nodes for the noise covariance, at least `order`.

    Returns
    -------
    Kernel
        Kernel shared by every caller with the same arguments. Do not modify its
        arrays. `holmc.kernels.make_kernel` returns an independent copy.

    Raises
    ------
    ValueError
        If an argument is outside its range.

    Notes
    -----
    Order 2 freezes the gradient during the step and solves the remaining linear
    system. Orders 3 and 4 use the splitting scheme with two Gauss-Legendre nodes.
    """
    if (
        order not in (1, 2, 3, 4)
        or not np.isfinite([step, gamma]).all()
        or step <= 0
        or gamma <= 0
        or noise_nodes < order
    ):
        raise ValueError("Check order, positive stepsize/friction and noise quadrature size")
    if order == 1:
        return Kernel(1, step, np.eye(1), np.array([[np.sqrt(2 * step)]]), ())
    if order == 2:
        # Integrate dx=v dt, dv=(-F(x_k)-gamma*v)dt + sqrt(2 gamma)dB.
        drift = np.array([[0.0, 1.0], [0.0, -gamma]])
        augmented = np.array([[0.0, 1.0, 0.0], [0.0, -gamma, -1.0], [0.0, 0.0, 0.0]])
        update = expm(step * augmented)[:2]
        noise = _noise_factor(drift, np.array([0.0, np.sqrt(2 * gamma)]), 2, step, noise_nodes)
        return Kernel(2, step, update[:, :2].copy(), noise, (update[:, 2:].copy(),))

    t, transport, noise, weights = _split_matrices(order, step, gamma, noise_nodes)
    first = np.zeros((2, order))
    first[:, 0] = 1
    first[:, 1] = t
    if order == 3:
        return Kernel(3, step, transport, noise, tuple(weights), first)

    # Integrate (t_i-s) times the two linear Lagrange basis functions.
    other = t[::-1]
    interpolation = (t[:, None] ** 3 / 6 - other * t[:, None] ** 2 / 2) / (t - other)
    second = first.copy()
    second[:, 2] = gamma * t**2 / 2
    second[:, 3] = gamma**2 * t**3 / 6
    second[:, 1] -= second[:, 3]
    return Kernel(4, step, transport, noise, tuple(weights), first, second, interpolation)
