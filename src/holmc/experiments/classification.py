"""Logistic targets, reference HMC, and finite-projection Wasserstein diagnostics."""

import zipfile
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_triangular
from scipy.optimize import minimize
from scipy.special import expit

from .._transitions import make_kernel
from ._common import DIMENSIONS, SEED, STEPS, Measurements


@dataclass
class Logistic:
    """One row per distinct design point. Counts are exact binomial sufficient statistics."""

    design: np.ndarray
    trials: np.ndarray
    successes: np.ndarray
    precision: float

    def __post_init__(self):
        self.d = self.design.shape[1]
        gram = self.design.T @ (self.trials[:, None] * self.design)
        self.bound = self.precision + np.linalg.eigvalsh(gram)[-1] / 4
        self.scale = np.sqrt(self.bound)
        self.scaled_design = self.design / self.scale
        self.scaled_precision = self.precision / self.bound
        fit = minimize(
            self.value_gradient,
            np.zeros(self.d),
            jac=True,
            method="L-BFGS-B",
            options={"ftol": 1e-14, "gtol": 1e-9},
        )
        if not fit.success and np.max(np.abs(fit.jac)) > 1e-4:
            raise RuntimeError(fit.message)
        self.mode = fit.x
        prob = expit(self.design @ self.mode)
        weights = self.trials * prob * (1 - prob)
        hessian = self.design.T @ (weights[:, None] * self.design) + self.precision * np.eye(
            self.d
        )
        self.chol = np.linalg.cholesky(hessian)

    def value_gradient(self, theta):
        """Negative log posterior and gradient in the original coefficient coordinates."""
        logits = self.design @ theta
        value = self.trials @ np.logaddexp(0, logits) - self.successes @ logits
        residual = self.trials * expit(logits) - self.successes
        return value + self.precision * (
            theta @ theta
        ) / 2, self.design.T @ residual + self.precision * theta

    def gradient(self, packed):
        """Full-data force in x = sqrt(L) theta, including both quadrature nodes."""
        x = packed.reshape(-1, self.d)
        residual = x @ self.scaled_design.T
        expit(residual, out=residual)
        residual *= self.trials
        residual -= self.successes
        force = residual @ self.scaled_design + self.scaled_precision * x
        return force.reshape(packed.shape)


def synthetic(d, ratio, seed):
    """Four Bernoulli trials at each of d distinct, nonorthogonal dense design points."""
    rng = np.random.default_rng([seed, d, ratio])
    left = np.linalg.qr(rng.normal(size=(d, d)))[0]
    right = np.linalg.qr(rng.normal(size=(d, d)))[0]
    singular = np.sqrt(ratio - 1) * np.geomspace(0.5, 1, d)
    design = (left * singular) @ right.T
    truth = rng.normal(size=d)
    counts = rng.binomial(4, expit(design @ truth))
    target = Logistic(design, np.full(d, 4.0), counts.astype(float), 1.0)
    displacement = solve_triangular(target.chol.T, np.ones(d))
    return target, target.mode + displacement


def wisconsin(path):
    with zipfile.ZipFile(path) as f:
        data = np.loadtxt(f.open("wdbc.data"), delimiter=",", dtype=str)
    x = data[:, 2:].astype(float)
    if x.shape != (569, 30) or set(data[:, 1]) != {"B", "M"}:
        raise ValueError("Unexpected Wisconsin data format")
    x = (x - x.mean(axis=0)) / x.std(axis=0)
    target = Logistic(
        np.column_stack((np.ones(len(x)), x)),
        np.ones(len(x)),
        (data[:, 1] == "M").astype(float),
        25.0,
    )
    return target, np.zeros(target.d)


def hmc_reference(target, seed, draws=4096, warmup=512, *, validate=True):
    """Four independent Metropolis-corrected HMC chains in MAP Hessian coordinates."""
    from arviz_stats.base import array_stats

    rng = np.random.default_rng(seed)
    # theta = mode + z @ inverse(chol). Precondition only the reference sampler.
    transform = solve_triangular(target.chol, np.eye(target.d), lower=True)
    design = transform @ target.design.T
    base = target.design @ target.mode
    prior = target.precision * transform @ transform.T
    linear = target.precision * target.mode @ transform.T

    def force(z):
        residual = target.trials * expit(z @ design + base) - target.successes
        return residual @ design.T + z @ prior + linear

    def energy(z, p):
        logits = z @ design + base
        nll = np.logaddexp(0, logits) @ target.trials - logits @ target.successes
        return nll + 0.5 * np.sum(p**2 + z * (z @ prior), axis=1) + z @ linear

    z = rng.normal(size=(4, target.d))
    samples = np.empty((4, draws, target.d))
    accepted = np.zeros(4)
    divergences = 0
    dt = 0.22
    for i in range(warmup + draws):
        momentum = rng.normal(size=z.shape)
        current = energy(z, momentum)
        position = z.copy()
        # Random durations reduce resonance. Independent choices in the four chains.
        lengths = rng.integers(5, 12, size=4)
        grad = force(position)
        for j in range(lengths.max()):
            step = dt * (j < lengths)[:, None]
            momentum -= 0.5 * step * grad
            position += step * momentum
            grad = force(position)
            momentum -= 0.5 * step * grad
        difference = energy(position, momentum) - current
        take = np.log(rng.random(4)) < -difference
        z[take] = position[take]
        if i >= warmup:
            samples[:, i - warmup] = z @ transform + target.mode
            accepted += take
            divergences += np.count_nonzero(
                ~np.isfinite(difference) | (np.abs(difference) > 100)
            )

    by_parameter = samples.transpose(2, 0, 1)
    diagnostics = {
        "acceptance": float(accepted.mean() / draws),
        "divergences": int(divergences),
        "max_rhat": float(array_stats.rhat(by_parameter).max()),
        "min_bulk_ess": float(array_stats.ess(by_parameter, method="bulk").min()),
        "min_tail_ess": float(array_stats.ess(by_parameter, method="tail", prob=0.05).min()),
    }
    if validate and not (
        diagnostics["max_rhat"] < 1.01
        and diagnostics["min_bulk_ess"] > 400
        and diagnostics["min_tail_ess"] > 400
        and divergences == 0
    ):
        raise ArithmeticError(f"Reference diagnostics failed: {diagnostics}")
    return samples, diagnostics


class SlicedDistance:
    """Exact 1D empirical transport on each fixed direction, averaged in squared units."""

    def __init__(self, samples, size, directions, seed):
        rng = np.random.default_rng(seed)
        d = samples.shape[-1]
        self.size = size
        self.directions = rng.normal(size=(d, directions))
        self.directions /= np.linalg.norm(self.directions, axis=0)
        # Two chains define the reference. Two disjoint chains calibrate finite-sample noise.
        ref = samples[:2].reshape(-1, d)
        projected = np.sort(ref @ self.directions, axis=0)
        bins = projected.reshape(size, -1, directions)
        self.quantiles = bins.mean(axis=1)
        self.within = bins.var(axis=1).mean()
        null = samples[2:].reshape(-1, d)
        groups = rng.permutation(null).reshape(-1, size, d)
        self.floor = np.array([self(group) for group in groups])

    def __call__(self, positions):
        empirical = np.sort(positions @ self.directions, axis=0)
        # This equals repeating every sorted endpoint len(ref)/size times.
        return np.sqrt(np.mean((empirical - self.quantiles) ** 2) + self.within)


def endpoint_paths(target, initial, order, step_id, grid, seed, size):
    """Yield one position per independent chain, keeping chain identity between checkpoints."""
    advance = make_kernel(order, STEPS[step_id], 1.0).bind_gradient(target.gradient)
    rng = np.random.default_rng([*seed, 2, order, step_id])
    state = rng.standard_normal((order, size * target.d))
    state[0] = np.tile(target.scale * initial, size)
    previous = 0
    for k in grid:
        for _ in range(k - previous):
            state = advance(state, rng.standard_normal(state.shape))
        previous = k
        yield state[0].reshape(size, target.d) / target.scale


def _ensemble(job):
    target, initial, metric, grid, seed, p, j, size, repeats, observed = job
    reps = []
    for rep in range(repeats):
        keys = [*seed, rep] if observed else seed
        reps.append(
            [metric(x) for x in endpoint_paths(target, initial, p, j, grid, keys, size)]
        )
    return p, STEPS[j], grid, np.asarray(reps)


def _case(job, mapper=map):
    d, b, data, paper = job
    target, initial = wisconsin(data) if data else synthetic(d, b, SEED)
    key = "wisconsin" if data else f"d{d}-b{b}"
    ratio = target.bound / target.precision
    seed = [SEED, target.d, round(ratio)]
    size = 512 if paper else 64
    ref, diag = hmc_reference(
        target,
        [*seed, 0],
        draws=4096 if paper else 128,
        warmup=512 if paper else 32,
        validate=paper,
    )
    metric = SlicedDistance(ref, size, 128 if paper else 16, [*seed, 1])
    low, med, high = np.percentile(metric.floor, [5, 50, 95])
    tol = 0.02 if data else 0.1
    if paper and high >= tol:
        raise ArithmeticError(f"{key}: tolerance below simulated reference resolution.")
    diag.update(
        n=int(target.trials.sum()),
        d=target.d,
        bound=float(ratio),
        p05=low,
        median=med,
        p95=high,
        chains=size,
        reference_draws=len(ref[0]) * 2,
        validated=paper,
    )
    ensembles = []
    for j, h in enumerate(STEPS):
        if not paper and h not in (0.4, 0.8):
            continue
        last = 800 if data else int(np.ceil((26 if b == 4 else 36) / h))
        grid = np.unique(
            np.r_[0, np.rint(np.geomspace(1, last, 100 if data else 82)).astype(int)]
        )
        if not paper:
            grid = np.arange(13)
        for p in range(1, 5):
            keys = [*seed, 4] if data else seed
            ensembles.append(
                (
                    target,
                    initial,
                    metric,
                    grid,
                    keys,
                    p,
                    j,
                    size,
                    3 if data and paper else 1,
                    bool(data),
                )
            )
    return key, diag, list(mapper(_ensemble, ensembles))


def run(out, data, paper, workers):
    """Estimate endpoint laws with independent chains; retain the Wisconsin repeats."""
    from concurrent.futures import ProcessPoolExecutor

    jobs = (
        [(None, None, data, paper)]
        if data
        else [(d, b, None, paper) for d in (DIMENSIONS if paper else (16,)) for b in (4, 16)]
    )
    result = Measurements(out)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        # Parallelize by target for the grid and by configuration for the single real target.
        cases = [_case(jobs[0], pool.map)] if data else pool.map(_case, jobs)
        for key, diag, curves in cases:
            result.reference[key] = diag
            for p, h, grid, reps in curves:
                if data:
                    result.curves[f"repeats_{p}_{h}"] = reps
                result.add(
                    key, p, h, grid, np.median(reps, axis=0), 0.02 if data else [0.075, 0.1]
                )
            print("Measured", key, flush=True)
    result.save()
