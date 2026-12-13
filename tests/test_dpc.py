"""Test cho DPC baseline (issue #14)."""

import numpy as np
import pytest
from scipy.spatial.distance import cdist
from sklearn.datasets import make_blobs
from sklearn.metrics import normalized_mutual_info_score

from src.baselines.dpc import DPC


@pytest.fixture(scope="module")
def blobs():
    X, y = make_blobs(n_samples=600, centers=[[0, 0], [6, 0], [0, 6]], cluster_std=0.8, random_state=0)
    return X, y


def brute_force(X, dc, kernel):
    """Cài đặt trực tiếp bằng ma trận N×N đầy đủ, chỉ dùng cho dữ liệu nhỏ để đối chiếu."""
    D = cdist(X, X)
    K = np.exp(-D / dc) if kernel == "exponential" else np.exp(-((D / dc) ** 2))
    rho = K.sum(axis=1) - 1
    n = len(X)
    delta, nearest = np.empty(n), np.full(n, -1)
    for i in range(n):
        higher = np.flatnonzero(rho > rho[i])
        if higher.size == 0:
            delta[i] = D[i].max()
        else:
            j = higher[np.argmin(D[i, higher])]
            nearest[i], delta[i] = j, D[i, j]
    return rho, delta, nearest


@pytest.mark.parametrize("kernel", ["exponential", "gaussian"])
@pytest.mark.parametrize("block_size", [7, 1000])
def test_matches_brute_force(blobs, kernel, block_size):
    X = blobs[0][:200]
    model = DPC(n_clusters=3, kernel=kernel, block_size=block_size).fit(X)
    rho, delta, nearest = brute_force(X, model.dc_, kernel)
    np.testing.assert_allclose(model.rho_, rho, rtol=1e-10)
    np.testing.assert_allclose(model.delta_, delta, rtol=1e-10)
    np.testing.assert_array_equal(model.nearest_higher_, nearest)


def test_dc_gives_requested_neighbor_fraction(blobs):
    X = blobs[0]
    model = DPC(neighbor_fraction=0.02, n_dc_samples=10_000).fit(X)  # N < mẫu: d_c chính xác
    D = cdist(X, X)
    np.fill_diagonal(D, np.inf)
    avg_neighbors = np.mean(np.sum(D < model.dc_, axis=1))
    assert avg_neighbors == pytest.approx(0.02 * (len(X) - 1), rel=0.05)


def test_dc_sampled_estimate_close_to_exact(blobs):
    X = blobs[0]
    exact = DPC(n_dc_samples=10_000).fit(X).dc_
    sampled = DPC(n_dc_samples=200).fit(X).dc_
    assert sampled == pytest.approx(exact, rel=0.1)


def test_recovers_well_separated_blobs(blobs):
    X, y = blobs
    labels = DPC(n_clusters=3).fit_predict(X)
    assert normalized_mutual_info_score(y, labels) > 0.95
    assert set(labels) == {0, 1, 2}


def test_labels_for_reuses_fit(blobs):
    X, _ = blobs
    model = DPC(n_clusters=3).fit(X)
    np.testing.assert_array_equal(model.labels_for(3), model.labels_)
    for n in (1, 2, 5):
        labels = model.labels_for(n)
        assert labels.min() == 0 and labels.max() == n - 1
    assert np.all(model.labels_for(1) == 0)


def test_centers_have_largest_gamma_and_own_label(blobs):
    model = DPC(n_clusters=3).fit(blobs[0])
    assert set(model.centers_) == set(np.argsort(-model.gamma_)[:3])
    np.testing.assert_array_equal(model.labels_[model.centers_], np.arange(3))


def test_densest_point_is_always_a_center():
    model = DPC(n_clusters=2).fit(np.random.default_rng(0).normal(size=(100, 2)))
    model.gamma_ = np.zeros_like(model.gamma_)
    model.gamma_[:2] = 1.0  # ép top γ không chứa điểm mật độ lớn nhất
    _, centers = model._assign(2)
    assert np.argmax(model.rho_) in centers


def test_ties_in_density_still_assign_every_point():
    X = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0]])  # ρ hai đầu bằng nhau, hai giữa bằng nhau
    model = DPC(n_clusters=1, neighbor_fraction=0.3).fit(X)
    assert np.sum(model.nearest_higher_ == -1) == 1
    assert np.all(model.labels_ == 0)


@pytest.mark.parametrize(
    "kwargs", [{"kernel": "cosine"}, {"neighbor_fraction": 0}, {"neighbor_fraction": 1.5}]
)
def test_invalid_parameters(kwargs):
    with pytest.raises(ValueError):
        DPC(**kwargs)


def test_invalid_n_clusters(blobs):
    model = DPC(n_clusters=3).fit(blobs[0][:50])
    with pytest.raises(ValueError):
        model.labels_for(0)
    with pytest.raises(ValueError):
        model.labels_for(51)


def test_all_duplicates_rejected():
    with pytest.raises(ValueError, match="d_c = 0"):
        DPC().fit(np.zeros((20, 2)))
