"""Test cho TWO-NN (issue #8): ước lượng đúng trên dữ liệu biết trước số chiều."""

import numpy as np
import pytest
from sklearn.neighbors import NearestNeighbors

from src.intrinsic_dimension import twonn


def two_nn_distances(X):
    """Khoảng cách tới láng giềng thứ 1 và 2 (bỏ chính điểm đó)."""
    dist, _ = NearestNeighbors(n_neighbors=3).fit(X).kneighbors(X)
    return dist[:, 1:]


@pytest.mark.parametrize("d", [1, 2, 3, 5, 8])
def test_uniform_hypercube(d):
    X = np.random.default_rng(0).uniform(size=(5000, d))
    assert twonn(two_nn_distances(X)) == pytest.approx(d, rel=0.1)


def test_plane_embedded_in_high_dimension():
    """Mặt phẳng 2D xoay ngẫu nhiên trong không gian 10D: d phải ≈ 2, không phải 10."""
    rng = np.random.default_rng(1)
    Z = rng.uniform(size=(5000, 2))
    Q, _ = np.linalg.qr(rng.normal(size=(10, 10)))
    X = Z @ Q[:2]
    assert twonn(two_nn_distances(X)) == pytest.approx(2, rel=0.1)


def test_curved_manifold():
    """Mặt cầu S² trong R³ là đa tạp 2 chiều."""
    rng = np.random.default_rng(2)
    X = rng.normal(size=(5000, 3))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    assert twonn(two_nn_distances(X)) == pytest.approx(2, rel=0.1)


def test_exact_pareto():
    """Nếu μ sinh đúng từ Pareto(d) thì ước lượng phải rất sát d."""
    rng = np.random.default_rng(3)
    d = 4.0
    mu = (1 - rng.uniform(size=20000)) ** (-1 / d)  # nghịch đảo CDF F(μ) = 1 − μ^(−d)
    distances = np.column_stack([np.ones_like(mu), mu])
    assert twonn(distances) == pytest.approx(d, rel=0.03)


def test_duplicates_are_ignored():
    rng = np.random.default_rng(4)
    X = rng.uniform(size=(3000, 2))
    X = np.vstack([X, X[:50]])  # 50 điểm trùng → r1 = 0
    assert twonn(two_nn_distances(X)) == pytest.approx(2, rel=0.1)


def test_extra_columns_ignored():
    X = np.random.default_rng(5).uniform(size=(3000, 3))
    dist, _ = NearestNeighbors(n_neighbors=11).fit(X).kneighbors(X)
    assert twonn(dist[:, 1:]) == pytest.approx(twonn(dist[:, 1:3]))


def test_discard_zero_is_finite():
    X = np.random.default_rng(6).uniform(size=(2000, 2))
    assert np.isfinite(twonn(two_nn_distances(X), discard_fraction=0.0))


@pytest.mark.parametrize(
    "distances, kwargs",
    [
        (np.ones((10, 1)), {}),                        # thiếu cột thứ 2
        (np.ones(10), {}),                             # không phải mảng 2 chiều
        (np.ones((10, 2)) * [1, 2], {"discard_fraction": 1.0}),
        (np.zeros((10, 2)), {}),                       # mọi điểm trùng nhau
        (np.ones((10, 2)), {}),                        # μ = 1 hết
        (np.array([[1.0, 2.0]] * 9 + [[1.0, np.nan]]), {}),   # NaN
        (np.array([[1.0, 2.0]] * 9 + [[1.0, np.inf]]), {}),   # vô hạn
        (np.array([[1.0, 2.0]] * 9 + [[2.0, 1.0]]), {}),      # r2 < r1: cột chưa sắp
        (np.array([[1.0, 2.0]] * 9 + [[-1.0, 1.0]]), {}),     # khoảng cách âm
    ],
)
def test_invalid_input(distances, kwargs):
    with pytest.raises(ValueError):
        twonn(distances, **kwargs)
