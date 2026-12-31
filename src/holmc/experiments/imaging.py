"""Posterior denoising with a smooth pairwise prior on a 64-by-64 grid."""

from concurrent.futures import ProcessPoolExecutor

import numpy as np
from PIL import Image

from .._transitions import make_kernel
from ._common import STEPS, Measurements

SEED = 20261230
J = 128
D = 4096
L = 900.1
scale = np.sqrt(L)


def rng(*keys):
    return np.random.default_rng([SEED, *keys])


class ImageTarget:
    """All pixel states are scaled. Observables use original intensity units."""

    def __init__(self, source):
        clean = np.asarray(Image.open(source))[224:288, 224:288].flatten() / 255
        y = clean + 0.1 * rng(0).standard_normal(D)
        index = np.arange(D).reshape(64, 64)
        starts = np.r_[index[:, :-1].ravel(), index[:-1].ravel()]
        ends = np.r_[index[:, 1:].ravel(), index[1:].ravel()]
        pick = np.argsort(-np.abs(y[ends] - y[starts]))[:10]
        directions = rng(1).standard_normal((D, J))
        directions /= np.linalg.norm(directions, axis=0)
        self.clean, self.y = clean, y
        self.starts, self.ends = starts[pick], ends[pick]
        self.directions = directions

    def obs(self, theta):
        directions, starts, ends = self.directions, self.starts, self.ends
        return np.column_stack((theta @ directions, theta[:, ends] - theta[:, starts]))

    def energy(self, x):
        y = self.y
        theta = x / scale
        a = theta.reshape(-1, 64, 64)
        val = 50 * np.sum((theta - y) ** 2, axis=1) + 0.05 * np.sum(theta**2, axis=1)
        for axis in [1, 2]:
            val += np.log(np.cosh(np.diff(a, axis=axis) * 10)).sum(axis=(1, 2))
        return val

    def grad(self, x):
        y = self.y
        a = x.reshape(-1, 64, 64)
        g = x.reshape(-1, D) * (100.1 / L) - (100 / scale) * y
        g = g.reshape(-1, 64, 64)
        dh = np.tanh((a[:, :, 1:] - a[:, :, :-1]) * (10 / scale)) * (10 / scale)
        g[:, :, 1:] += dh
        g[:, :, :-1] -= dh
        dv = np.tanh((a[:, 1:, :] - a[:, :-1, :]) * (10 / scale)) * (10 / scale)
        g[:, 1:, :] += dv
        g[:, :-1, :] -= dv
        return g.reshape(x.shape)

    def check_grad(self):
        y, energy, grad = self.y, self.energy, self.grad
        x = scale * y + rng(99).normal(size=(8, D))
        v = rng(98).normal(size=x.shape)
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        e = 1e-4
        dif = (energy(x + e * v) - energy(x - e * v)) / (2 * e)
        err = np.max(np.abs(dif - (grad(x) * v).sum(axis=1)))
        if not err < 2e-7:
            raise ArithmeticError("Image gradient check failed")
        return float(err)

    def hmc(self, job):
        chain, draws, burn = job
        y, energy, grad, obs = self.y, self.energy, self.grad, self.obs
        random = rng(2, chain)
        dt = 0.24
        x = scale * y[None, :] + random.normal(size=(1, D)) * 2
        values = np.empty((draws, D))
        diff = []
        acc = 0
        potential = energy(x)[0]
        for n in range(-burn, draws):
            p = random.normal(size=x.shape)
            start = potential + 0.5 * (p @ p.T).item()
            q = x.copy()
            length = random.integers(9, 18)
            p -= 0.5 * dt * grad(q)
            for j in range(length):
                q += dt * p
                p -= (dt if j < length - 1 else 0.5 * dt) * grad(q)
            proposed = energy(q)[0]
            de = proposed + 0.5 * (p @ p.T).item() - start
            take = np.log(random.random()) < -de
            if take:
                x = q
                potential = proposed
            if n >= 0:
                values[n] = x[0] / scale
                acc += int(take)
                diff.append(de)

        if not np.isfinite(diff).all():
            raise ArithmeticError("Nonfinite HMC energy")
        projections = obs(values)
        summary = values.mean(axis=0), values.var(axis=0)
        return projections, *summary, acc / draws, np.max(np.abs(diff))


def errors(sample, ref):
    n = len(sample)
    if len(ref) % n:
        raise ValueError("Reference size must be divisible by ensemble size")
    residual = np.sort(sample, axis=0)[:, None, :] - ref.reshape(n, -1, J + 10)
    dist = np.sqrt(np.mean(residual**2, axis=(0, 1)))
    return np.r_[np.sqrt(np.mean(dist[:J] ** 2)), dist[J:].max(), dist[J:]]


def reference(target, paper, pool, result):
    """Reserve half of the chains for a held-out error calibration."""
    from arviz_stats.base import array_stats

    discrepancy = target.check_grad()
    draws, burn = (8192, 512) if paper else (64, 8)
    chains = pool.map(target.hmc, [(i, draws, burn) for i in range(4)])
    obs_chains, means, variances, acc, err = map(np.array, zip(*chains))
    ref = np.sort(np.vstack(obs_chains[:2]), axis=0)
    hold = np.vstack(obs_chains[2:])
    stats = obs_chains.transpose(2, 0, 1)
    diag = {
        "acceptance": acc.tolist(),
        "max_dH": err.tolist(),
        "validated": paper,
        "gradient_discrepancy": discrepancy,
        "draws_per_chain": draws,
        "max_rhat": float(array_stats.rhat(stats).max()),
        "min_bulk": float(array_stats.ess(stats, method="bulk").min()),
        "min_tail": float(array_stats.ess(stats, method="tail", prob=0.05).min()),
    }
    if paper and not (
        diag["max_rhat"] < 1.01
        and min(diag["min_bulk"], diag["min_tail"]) > 400
        and np.max(err) < 100
    ):
        raise ArithmeticError(f"Reference diagnostics failed: {diag}")
    for n in [512, 1024, 2048, 4096] if paper else [16]:
        random = rng(3, n)
        calibration = np.array(
            [
                errors(block, ref)
                for _ in range((128 if paper else 8) * n // len(hold))
                for block in random.permutation(hold).reshape(-1, n, J + 10)
            ]
        )
        result.curves[f"calibration_{n}"] = calibration
        diag[str(n)] = np.percentile(calibration[:, :2], [5, 50, 95], axis=0).tolist()
    if paper and max(diag["2048"][2]) >= 0.01:
        raise ArithmeticError("Image reference error exceeds tolerance.")
    result.reference = diag
    result.curves.update(
        clean=target.clean,
        noisy=target.y,
        starts=target.starts,
        ends=target.ends,
        mean=means[:2].mean(axis=0),
        sd=np.sqrt(variances[:2].mean(axis=0) + means[:2].var(axis=0)),
    )
    diag["rmse_observed"] = float(np.sqrt(np.mean((target.y - target.clean) ** 2)))
    diag["rmse_posterior_mean"] = float(
        np.sqrt(np.mean((result.curves["mean"] - target.clean) ** 2))
    )
    return ref


def sample(job):
    """Stream independent chains to keep storage proportional to the observables."""
    target, ref, p, idx, rep, n, k = job
    advance = make_kernel(p, STEPS[idx], 1.0).bind_gradient(target.grad)
    random = np.random.Generator(np.random.PCG64DXSM([SEED, 4, p, idx, rep]))
    vals = np.empty((n, k, J + 10))
    poses = np.empty((k, D))
    noise = np.empty((k, p, D))
    for i in range(n):
        state = random.standard_normal((p, D))
        state[0] = scale * target.y
        random.standard_normal(out=noise)
        for j, z in enumerate(noise):
            state = advance(state, z)
            poses[j] = state[0]
        vals[i] = target.obs(poses / scale)
    initial = np.tile(target.obs(target.y[None, :]), (n, 1))
    scores = np.array([errors(initial, ref)] + [errors(vals[:, i], ref) for i in range(k)])
    return p, STEPS[idx], rep, scores


def run(out, data, paper, workers):
    target = ImageTarget(data)
    result = Measurements(out)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        ref = reference(target, paper, pool, result)
        n = 2048 if paper else 16
        result.reference["chains"] = n
        jobs = [
            (target, ref, p, idx, rep, n, k)
            for rep, k in enumerate((40, 80) if paper else (6, 12))
            for idx in ([5] if rep else (range(6) if paper else (4, 5)))
            for p in range(1, 5)
        ]
        for p, h, rep, scores in pool.map(sample, jobs):
            run = "followup" if rep else "grid"
            result.curves[f"edges_{run}_{p}_{h}"] = scores[:, 2:]
            for j, metric in enumerate(("sliced", "max_edge")):
                result.add(
                    "image",
                    p,
                    h,
                    np.arange(len(scores)),
                    scores[:, j],
                    0.01,
                    metric=metric,
                    run=run,
                )
            print("Measured image", run, p, h, flush=True)
    result.save()
