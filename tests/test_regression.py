from itertools import combinations

import numpy as np
import pytest
from scipy.special import expit

from holmc import (
    BayesianLinearRegression,
    BayesianLogisticRegression,
    Langevin,
    LinearRegressionTarget,
    LogisticRegressionTarget,
)

X = np.column_stack((np.ones(6), np.linspace(-2, 2, 6)))
Y = np.array([0, 0, 1, 0, 1, 1])


@pytest.fixture(params=["linear", "logistic"])
def target(request):
    if request.param == "linear":
        return LinearRegressionTarget(X, Y, prior_sd=1.7, noise_sd=0.6)
    return LogisticRegressionTarget(X, Y, prior_sd=1.7)


@pytest.mark.parametrize("size", [1, 2, 6])
def test_batch_average_is_full_gradient_at_both_nodes(target, size):
    points = np.array([[0.1, 0.6], [-0.3, 0.2]])
    estimates = [target.batch_gradient(points, idx) for idx in combinations(range(6), size)]
    np.testing.assert_allclose(np.mean(estimates, axis=0), target.gradient(points), atol=1e-14)


@pytest.mark.parametrize("p", [1, 2, 3, 4])
def test_seeded_batches_and_full_size_bypass(target, p):
    def run(batch):
        sampler = Langevin(0.05, order=p, batch_size=batch, velocity_init="normal")
        return sampler.sample_chains(target, chains=2, draws=8, warmup=3, seed=456)

    full = run(None)
    np.testing.assert_array_equal(full, run(6))
    draws = run(2)
    np.testing.assert_array_equal(draws, run(2))
    assert not np.array_equal(draws[0], draws[1])
    assert not np.array_equal(draws, full)


@pytest.mark.parametrize("p,rounds", [(1, 1), (2, 1), (3, 1), (4, 2)])
def test_one_subset_per_round(target, p, rounds):
    records = []
    estimate = target.batch_gradient

    def record(points, indices):
        assert points.shape == ((2,) if p < 3 else (2, 2))
        assert len(set(indices)) == 2
        records.append(tuple(indices))
        return estimate(points, indices)

    target.batch_gradient = record
    Langevin(0.1, order=p, batch_size=2).sample(target, draws=6, seed=42)
    assert len(records) == 6 * rounds
    assert len(set(records)) > 1
    if p == 4:
        assert any(a != b for a, b in zip(records[::2], records[1::2]))


@pytest.mark.parametrize("p", [3, 4])
def test_posterior_moments_and_predictions(p):
    model = BayesianLinearRegression(prior_sd=2, noise_sd=0.5)
    fit = model.fit(
        X,
        Y,
        sampler=Langevin(0.4, order=p, velocity_init="normal"),
        draws=4500,
        warmup=300,
        chains=3,
        seed=1234,
    )
    covariance = np.linalg.inv(4 * X.T @ X + 0.25 * np.eye(2))
    mean = covariance @ (4 * X.T @ Y)
    assert fit.chain_draws.shape == (3, 4500, 2)
    np.testing.assert_allclose(fit.summary()["mean"], mean, atol=0.022)
    np.testing.assert_allclose(np.cov(fit.draws.T), covariance, atol=0.006)
    np.testing.assert_allclose(fit.predict(X), X @ fit.draws.mean(axis=0))
    assert fit.sample_posterior_predictive(X, seed=4).shape == (13500, 6)


def test_logistic_predictions():
    fit = BayesianLogisticRegression().fit(
        X, Y, sampler=Langevin(0.1, 4, batch_size=3), draws=100, chains=2, warmup=20, seed=123
    )
    expected = expit(fit.draws @ X.T).mean(axis=0)
    np.testing.assert_allclose(fit.predict_proba(X), np.column_stack((1 - expected, expected)))
    np.testing.assert_allclose(fit.predict(X), expected)
    assert set(np.unique(fit.sample_posterior_predictive(X, seed=4))) == {0, 1}


@pytest.mark.parametrize(
    "options",
    [
        {"order": 5},
        {"order": True},
        {"batch_size": 0},
        {"batch_size": 1.5},
        {"velocity_init": "bad"},
        {"friction": 1},
        {"order": 4, "friction": np.inf},
    ],
)
def test_invalid_settings(options):
    with pytest.raises(ValueError):
        Langevin(0.1, **options)


def test_invalid_input(target):
    with pytest.raises(ValueError, match="batch_size"):
        Langevin(0.2, batch_size=7).sample(target, draws=1)
    with pytest.raises(ValueError, match="indices"):
        target.batch_gradient(np.zeros(2), [-1])
    with pytest.raises(ValueError, match="initial_position"):
        Langevin(0.1).sample(target, draws=1, initial_position=[0, np.nan])
    with pytest.raises(ValueError, match="only 0 and 1"):
        BayesianLogisticRegression().fit(X, Y + 1, sampler=Langevin(0.2), draws=1)
