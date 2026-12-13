"""Test cho baseline sklearn (issue #15)."""

import numpy as np
import pytest
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import normalized_mutual_info_score

from src.baselines.sklearn_baselines import bayesian_gmm, hdbscan, spectral


@pytest.fixture(scope="module")
def blobs():
    return make_blobs(n_samples=600, centers=[[0, 0], [8, 0], [0, 8]], cluster_std=0.8, random_state=0)


def test_spectral_recovers_blobs(blobs):
    X, y = blobs
    labels = spectral(X, n_clusters=3)
    assert normalized_mutual_info_score(y, labels) > 0.95
    assert set(labels) == {0, 1, 2}


def test_spectral_handles_non_convex_shapes():
    X, y = make_moons(n_samples=600, noise=0.05, random_state=0)
    assert normalized_mutual_info_score(y, spectral(X, n_clusters=2)) > 0.9


def test_spectral_is_deterministic(blobs):
    X, _ = blobs
    np.testing.assert_array_equal(spectral(X, 3), spectral(X, 3))


def test_bgmm_recovers_blobs_and_relabels_consecutively(blobs):
    X, y = blobs
    labels = bayesian_gmm(X, weight_concentration_prior=0.01)
    assert normalized_mutual_info_score(y, labels) > 0.95
    assert labels.min() == 0
    assert set(labels) == set(range(labels.max() + 1))


def test_bgmm_prior_changes_number_of_clusters(blobs):
    X, _ = blobs
    small = len(np.unique(bayesian_gmm(X, weight_concentration_prior=1e-3)))
    large = len(np.unique(bayesian_gmm(X, weight_concentration_prior=1e3)))
    assert small <= large


def test_bgmm_invalid_prior(blobs):
    with pytest.raises(ValueError):
        bayesian_gmm(blobs[0], weight_concentration_prior=0)


def test_hdbscan_recovers_blobs_with_noise():
    rng = np.random.default_rng(0)
    X, y = make_blobs(n_samples=600, centers=[[0, 0], [8, 0], [0, 8]], cluster_std=0.6, random_state=0)
    noise = rng.uniform(-4, 12, size=(60, 2))
    X = np.vstack([X, noise])
    labels = hdbscan(X, min_cluster_size=20)
    assert -1 in labels
    keep = labels[:600] != -1
    assert normalized_mutual_info_score(y[keep], labels[:600][keep]) > 0.95
    assert len(set(labels) - {-1}) == 3


def test_hdbscan_invalid_min_cluster_size(blobs):
    with pytest.raises(ValueError):
        hdbscan(blobs[0], min_cluster_size=1)


@pytest.mark.parametrize("fn, kwargs", [
    (spectral, {"n_clusters": 2}),
    (bayesian_gmm, {"weight_concentration_prior": 1.0}),
    (hdbscan, {"min_cluster_size": 5}),
])
def test_bad_input_shape(fn, kwargs):
    with pytest.raises(ValueError):
        fn(np.zeros(10), **kwargs)
