"""Check the explicit two-node reductions against the shared transition implementation."""

import numpy as np
import pytest
from scipy.integrate import quad_vec, solve_ivp
from scipy.special import expit

from holmc import LinearRegressionTarget, LogisticRegressionTarget
from holmc._transitions import make_kernel
from holmc.experiments._common import STEPS, crossing
from holmc.experiments.gaussian import Regression, wasserstein_curve


def free_transport(initial, gamma, h):
    """Integrate the force-free splitting equations without matrix exponentials."""
    p, d = initial.shape

    def drift(t, flat):
        stages = flat.reshape(p - 1, p, d)
        rate = np.zeros_like(stages)
        for j, stage in enumerate(stages):
            previous = stages[j - 1] if j else initial
            rate[j, 0] = stage[1]
            if j:
                rate[j, 1] = gamma * previous[2]
            for v in range(2, p - 1):
                rate[j, v] = gamma * (previous[v + 1] - stage[v - 1])
            rate[j, -1] = -gamma * (stage[-2] + stage[-1])
        return rate.ravel()

    solution = solve_ivp(
        drift, (0, h), np.tile(initial.ravel(), p - 1), method="DOP853", atol=5e-15, rtol=5e-14
    )
    assert solution.success
    return solution.y[:, -1].reshape(p - 1, p, d)[-1]


def brownian_response(p, gamma, z):
    q = gamma * z
    a = np.exp(-q)
    if p == 3:
        kernel = [z - (1 - a) / gamma, 1 - a, (2 + q) * a - 1]
    else:
        kernel = [
            (1 - a) / gamma - z + gamma * z * z / 2,
            a - 1 + q,
            2 - (2 + q) * a - q * q / 2,
            (2 + 2 * q + q * q / 2) * a - 1 - q + q * q / 2,
        ]
    return np.sqrt(2 * gamma) * np.array(kernel)


@pytest.mark.parametrize("p", [3, 4])
@pytest.mark.parametrize("gamma", [1.0, 2.0])
@pytest.mark.parametrize("h", STEPS)
def test_noise_covariance(p, gamma, h):
    def gram(t):
        z = brownian_response(p, gamma, t)
        return np.outer(z, z)

    expected = quad_vec(gram, 0, h)[0]
    d = make_kernel(p, h, gamma).noise
    np.testing.assert_allclose(d @ d.T, expected, rtol=1e-10, atol=2e-15)


@pytest.mark.parametrize("p", [3, 4])
@pytest.mark.parametrize("gamma", [1.0, 2.0])
@pytest.mark.parametrize("h", STEPS)
@pytest.mark.parametrize("linear", [True, False])
def test_explicit_update(p, gamma, h, linear):
    """Linear uses Au and Av1. Logistic interpolates the two initial gradients."""
    rng = np.random.default_rng(112)
    X = rng.normal(size=(8, 3))
    y = rng.integers(2, size=8)
    target = (LinearRegressionTarget if linear else LogisticRegressionTarget)(X, y)
    precision = X.T @ X + np.eye(3)
    center = np.linalg.solve(precision, X.T @ y) if linear else rng.normal(size=3)
    A = precision / target.scale**2

    def force(u):
        if linear:
            return u @ A
        theta = center + u / target.scale
        return ((expit(theta @ X.T) - y) @ X + theta) / target.scale

    state, noise = rng.normal(size=(2, p, 3))
    ker = make_kernel(p, h, gamma)
    t = h * (1 + np.array([-1, 1]) / np.sqrt(3)) / 2
    z = h - t
    q = gamma * z
    a = np.exp(-q)
    first = state[0] + t[:, None] * state[1]
    g = force(first)
    expected = free_transport(state, gamma, h) + ker.noise @ noise
    if p == 3:
        w = np.array([-z, -np.ones(2), 1 - a])
        expected += h / 2 * w @ g
    else:
        slope = state[1] @ A if linear else (g[1] - g[0]) / (t[1] - t[0])
        intercept = state[0] @ A if linear else g[0] - t[0] * slope
        refined = first + t[:, None] ** 2 / 2 * (gamma * state[2] - intercept)
        refined += t[:, None] ** 3 / 6 * (gamma**2 * (state[3] - state[1]) - slope)
        w = np.array(
            [
                gamma**2 * z**3 / 6,
                q * q / 2,
                a - 1 + q - q * q / 2 - q**3 / 6,
                q**3 / 6 - q + 2 - (q + 2) * a,
            ]
        )
        w2 = np.array([-z, -np.ones(2), q, 1 - a - q])
        expected += h / 2 * (w @ g + w2 @ force(refined))
    expected[0] += target.scale * center
    state[0] += target.scale * center
    actual = ker.bind_gradient(target.gradient)(state, noise)
    np.testing.assert_allclose(actual, expected, atol=1e-13, rtol=1e-13)


def test_exact_gaussian_ula_and_stopping():
    target = Regression.fit(np.ones((1, 1)), np.zeros(1), prior_variance=1)
    grid = np.array([0, 1, 4, 8])
    errors, bias, _ = wasserstein_curve(target, make_kernel(1, 0.5), np.zeros(1), grid)
    stationary = 1 / 0.75
    expected = np.abs(np.sqrt(stationary * (1 - 0.25**grid)) - 1) / np.sqrt(2)
    np.testing.assert_allclose(errors, expected, atol=1e-14)
    assert bias == pytest.approx((np.sqrt(stationary) - 1) / np.sqrt(2))
    assert crossing(grid, [0.2, 0.4, 0.1, 0.1], 0.25) is None
    assert crossing(grid, [0.2, 0.4, 0.1, 0.1], 0.25, bias=0.05) == 4
    assert crossing(grid, [0.2, 0.4, 0.1, 0.1], 0.25, bias=0.3) is None
