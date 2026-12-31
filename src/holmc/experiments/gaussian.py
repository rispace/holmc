"""Exact Gaussian position W2 for the two linear experiments."""

import io
import zipfile
from dataclasses import dataclass

import numpy as np

from .._transitions import make_kernel
from ._common import DIMENSIONS, SEED, STEPS, Measurements


@dataclass
class Regression:
    """The sampled coordinates are x = scale * theta, with maximum curvature 1."""

    precision: np.ndarray
    linear: np.ndarray
    scale: float
    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    mean: np.ndarray

    @classmethod
    def fit(cls, design, response, prior_variance=10.0, noise_variance=1.0):
        """Independent zero-mean Gaussian coefficients and known observation variance."""
        if prior_variance <= 0 or noise_variance <= 0:
            raise ValueError("Variances must be positive")
        precision = design.T @ design / noise_variance
        precision += np.eye(design.shape[1]) / prior_variance
        linear = design.T @ response / noise_variance
        values, vectors = np.linalg.eigh(precision)
        scale = np.sqrt(values[-1])
        mean = np.linalg.solve(precision, linear)
        return cls(
            precision / scale**2,
            linear / scale,
            scale,
            values / scale**2,
            vectors,
            scale * mean,
        )


def wasserstein_curve(target, kernel, initial_x, checkpoints):
    """Exact position W2 in coefficient units, bias at stationarity and spectral radius.

    Initial position is deterministic in scaled coordinates. Velocities start iid N(0,I).
    For each mode V_k = V_inf + B^k (V_0 - V_inf) (B^k)^T.
    Only the first row of B^k is needed for the position mean and variance.
    """
    lam = target.eigenvalues
    b = kernel.modes(lam)
    radius = np.max(np.abs(np.linalg.eigvals(b)))
    if radius >= 1:
        raise ValueError(f"Unstable transition, spectral radius = {radius:.8g}")
    p = kernel.order
    covariance = kernel.noise @ kernel.noise.T
    kron = np.einsum("nij,nkl->nikjl", b, b).reshape(len(lam), p * p, p * p)
    rhs = np.broadcast_to(covariance.reshape(-1, 1), (len(lam), p * p, 1))
    stationary = np.linalg.solve(np.eye(p * p) - kron, rhs).reshape(b.shape)
    residual = stationary - b @ stationary @ b.transpose(0, 2, 1) - covariance
    if np.max(np.abs(residual)) > 1e-10 or np.any(stationary[:, 0, 0] <= 0):
        raise ArithmeticError("Stationary covariance check failed")
    target_sd = 1 / np.sqrt(lam)
    bias = np.linalg.norm(np.sqrt(stationary[:, 0, 0]) - target_sd) / target.scale
    delta = np.eye(p) - stationary
    delta[:, 0, 0] -= 1
    offset = target.eigenvectors.T @ (initial_x - target.mean)
    row = np.broadcast_to(np.eye(p)[0], (len(lam), 1, p))
    distances = []
    previous = 0
    powers = {1: b}
    for k in checkpoints:
        gap = int(k) - previous
        if gap > 0:
            if gap not in powers:
                powers[gap] = np.linalg.matrix_power(b, gap)
            row = row @ powers[gap]
        previous = int(k)
        variance = stationary[:, 0, 0] + (row @ delta @ row.transpose(0, 2, 1))[:, 0, 0]
        if variance.min() < -1e-10:
            raise ArithmeticError("Negative position variance")
        mean = offset * row[:, 0, 0]
        sd_error = np.sqrt(np.maximum(variance, 0)) - target_sd
        distances.append(np.sqrt(mean @ mean + sd_error @ sd_error) / target.scale)
    return np.array(distances), bias, radius


def synthetic(d, condition):
    """Construct a dense regression with fixed posterior precision endpoints."""
    rng = np.random.default_rng([SEED, d, condition])
    n = 4 * d
    left = np.linalg.qr(rng.standard_normal((n, d)), mode="reduced")[0]
    right = np.linalg.qr(rng.standard_normal((d, d)))[0]
    spectrum = np.geomspace(2 / condition, 2, d)
    design = (left * np.sqrt(spectrum - 0.1)) @ right.T
    beta = rng.normal(scale=np.sqrt(10), size=d)
    response = design @ beta + rng.standard_normal(n)
    target = Regression.fit(design, response)
    # Each mode starts one posterior standard deviation from its mean.
    initial_x = target.mean + target.eigenvectors @ (1 / np.sqrt(target.eigenvalues))
    return target, initial_x, n


def air_quality(path):
    """UCI Air Quality (DOI 10.24432/C59K5F), CO on sensors and weather."""
    with zipfile.ZipFile(path) as archive:
        text = archive.read("AirQualityUCI.csv").decode("latin1").replace(",", ".")
    fields = [
        "CO(GT)",
        "PT08.S1(CO)",
        "PT08.S2(NMHC)",
        "PT08.S3(NOx)",
        "PT08.S4(NO2)",
        "PT08.S5(O3)",
        "T",
        "RH",
        "AH",
    ]
    header = text.splitlines()[0].split(";")
    values = np.genfromtxt(
        io.StringIO(text),
        delimiter=";",
        skip_header=1,
        usecols=[header.index(field) for field in fields],
    )
    values = values[np.all(np.isfinite(values) & (values != -200), axis=1)]
    predictors = values[:, 1:]
    predictors = (predictors - predictors.mean(axis=0)) / predictors.std(axis=0)
    design = np.column_stack([np.ones(len(values)), predictors])
    target = Regression.fit(design, values[:, 0])
    return target, np.zeros(design.shape[1]), len(values)


def checkpoints(condition, step):
    # Long enough to show the transient and the plateau for the displayed curves.
    last = max(512, int(np.ceil(max(170, 16 * condition) / step)))
    grid = np.geomspace(1, last, 800)
    return np.unique(np.r_[0, np.rint(grid).astype(int)])


def run(out, data, paper, workers):
    """Propagate exact moments rather than simulating a cloud of Gaussian draws."""
    result = Measurements(out)
    cases = (
        [(None, None)]
        if data
        else [(d, b) for b in (4, 16) for d in (DIMENSIONS if paper else (16, 32))]
    )
    for d, b in cases:
        target, start, n = air_quality(data) if data else synthetic(d, b)
        key = "air" if data else f"d{d}-b{b}"
        ratio = round(float(target.eigenvalues[-1] / target.eigenvalues[0]), 8)
        result.reference[key] = {
            "n": n,
            "dimension": len(start),
            "condition": ratio,
            "scale": target.scale,
        }
        for p in range(1, 5):
            for h in STEPS:
                grid = checkpoints(ratio, h)
                for gamma in (1, 2) if p > 1 else (1,):
                    curve, bias, _ = wasserstein_curve(
                        target, make_kernel(p, h, gamma), start, grid
                    )
                    result.add(
                        key,
                        p,
                        h,
                        grid,
                        curve,
                        0.001 if data else [0.05, 0.1, 0.2],
                        gamma=gamma,
                        bias=bias,
                        metric="W2",
                    )
        print("Measured", key, flush=True)
    result.save()
