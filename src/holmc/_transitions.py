"""Transition matrices for Langevin dynamics in scaled coordinates."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.linalg import expm


def _noise_factor(generator, forcing, order, step, nodes):
    """Integrate the shared noise kernel by a positive-weight Gram factorization."""
    points, weights = np.polynomial.legendre.leggauss(nodes)
    columns = []
    for point, weight in zip(points, weights):
        z = step * (point + 1) / 2
        kernel = expm(z * generator)[-order:] @ forcing
        columns.append(np.sqrt(step * weight / 2) * kernel)
    # QR of the transposed weighted kernels avoids squaring the condition number.
    return np.linalg.qr(np.column_stack(columns).T, mode="r").T


def _split_matrices(order, step, gamma, noise_nodes):
    """Block zero holds initial values. Each subsequent block is a splitting stage."""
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
    """All matrices are independent of dimension. Each state has shape (order, d)."""

    order: int
    step: float
    transport: np.ndarray
    noise: np.ndarray
    weights: tuple
    first: np.ndarray | None = None
    second: np.ndarray | None = None
    interpolation: np.ndarray | None = None

    def bind(self, precision, linear):
        """Bind the Gaussian regression force to this kernel."""

        def gradient(x):
            return x @ precision - linear

        return self.bind_gradient(gradient)

    def bind_gradient(self, gradient):
        """Accept a gradient on a vector or a batch of position rows.

        The returned function takes the state and an independent standard normal
        array of the same shape. Batched chains can be packed along the last axis.
        """
        h, r, l = self.step, self.transport, self.noise
        if self.order == 1:
            amplitude = l[0, 0]

            def ula(state, normal):
                force = gradient(state[0])
                return state - h * force + amplitude * normal

            return ula

        w = self.weights[0]
        if self.order == 2:

            def kinetic(state, normal):
                force = gradient(state[0])
                return r @ state + w * force + l @ normal

            return kinetic

        first = self.first
        if self.order == 3:

            def third(state, normal):
                g1 = gradient(first @ state)
                return r @ state + w @ g1 + l @ normal

            return third

        second, interpolation, w2 = self.second, self.interpolation, self.weights[1]

        def fourth(state, normal):
            g1 = gradient(first @ state)
            positions = second @ state - interpolation @ g1
            g2 = gradient(positions)
            return r @ state + w @ g1 + w2 @ g2 + l @ normal

        return fourth

    def modes(self, eigenvalues):
        """Return one (order, order) mean matrix per scaled Gaussian eigenvalue."""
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
    """Prepare the Gaussian update. Use the same friction for all velocity couplings."""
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
