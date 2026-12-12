"""Test ước lượng mật độ kNN với k cố định (issue #9)."""

from dataclasses import fields
from math import dist, gamma, log, pi
from typing import get_type_hints

import numpy as np
import pytest

from src.clustering import find_centers
from src.density import DensityResult, NeighborGraph, compute_neighbors, knn_density
from src.intrinsic_dimension import twonn


@pytest.fixture
def line_points():
    return np.array([[0.0], [1.0], [4.0], [10.0]])


@pytest.mark.parametrize(
    "d, unit_volume",
    [(1, 2), (2, pi), (3, 4 * pi / 3), (1.5, pi**0.75 / gamma(1.75))],
)
def test_knn_density_matches_ball_volume(line_points, d, unit_volume):
    result = knn_density(line_points, k=2, intrinsic_dim=d)

    # Theo thứ tự các điểm 0, 1, 4, 10, khoảng cách tới láng giềng thứ hai là 4, 3, 4, 9.
    radii = np.array([4.0, 3.0, 4.0, 9.0])
    np.testing.assert_allclose(result.log_rho, np.log(2 / (unit_volume * radii**d)))
    np.testing.assert_array_equal(result.neighbors.indices, [[1, 2], [0, 2], [1, 0], [2, 1]])
    np.testing.assert_array_equal(result.neighbors.distances[:, 1], radii)
    assert result.log_rho[1] > result.log_rho[0] > result.log_rho[3]


@pytest.mark.parametrize(
    "k, d, unit_volume",
    [(1, 2, pi), (5, 3, 4 * pi / 3), (10, 1.5, pi**0.75 / gamma(1.75)),
     (20, 2, pi), (50, 3, 4 * pi / 3)],
)
def test_knn_density_matches_brute_force(k, d, unit_volume):
    X = np.random.default_rng(31).normal(size=(64, 3))
    points = X.tolist()
    expected = []
    for i, point in enumerate(points):
        distances = sorted(dist(point, other) for j, other in enumerate(points) if i != j)
        volume = unit_volume * distances[k - 1] ** d
        expected.append(log(k / volume))

    result = knn_density(X, k, intrinsic_dim=d)
    np.testing.assert_allclose(result.log_rho, expected, rtol=1e-13, atol=1e-13)


@pytest.mark.parametrize("k", [5, 10, 20, 50])
def test_exp03_result_contract(k):
    X = np.random.default_rng(9).uniform(size=(64, 2))
    neighbors = compute_neighbors(X, k_max=51)
    result = knn_density(X, k, intrinsic_dim=2, neighbors=neighbors)

    assert isinstance(result, DensityResult)
    assert tuple(field.name for field in fields(result)) == (
        "log_rho", "log_rho_err", "k_hat", "neighbors", "intrinsic_dim", "method",
    )
    assert result.neighbors is neighbors
    assert result.intrinsic_dim == 2.0
    assert result.method == "knn"
    assert result.log_rho.shape == (len(X),)
    assert result.k_hat.dtype.kind in "iu"
    np.testing.assert_array_equal(result.k_hat, np.full(len(X), k))
    np.testing.assert_allclose(result.log_rho_err, np.full(len(X), 1 / np.sqrt(k)))


def test_precomputed_neighbors_can_use_another_metric():
    X = np.array([[0, 0], [2, 2], [3, 0], [9, 2]])
    neighbors = compute_neighbors(X, k_max=2, metric="manhattan")
    result = knn_density(X, k=1, intrinsic_dim=2, neighbors=neighbors)

    np.testing.assert_array_equal(neighbors.indices[0], [2, 1])
    np.testing.assert_array_equal(neighbors.distances[0], [3, 4])
    assert result.log_rho[0] == pytest.approx(np.log(1 / (pi * 3**2)))


def test_duplicates_exclude_self_and_keep_other_points():
    X = np.array([[0.0], [0.0], [0.0], [0.0], [2.0], [5.0]])
    nearest = compute_neighbors(X, k_max=1)
    np.testing.assert_array_equal(nearest.distances[:4, 0], np.zeros(4))
    assert np.all(nearest.indices[:, 0] != np.arange(len(X)))

    result = knn_density(X, k=4, intrinsic_dim=1)
    radii = np.array([2, 2, 2, 2, 2, 5])
    np.testing.assert_allclose(result.log_rho, np.log(4 / (2 * radii)), atol=1e-14)
    assert np.all(result.neighbors.indices != np.arange(len(X))[:, None])
    repeated = knn_density(X, k=4, intrinsic_dim=1)
    np.testing.assert_array_equal(result.neighbors.indices, repeated.neighbors.indices)
    np.testing.assert_array_equal(result.log_rho, repeated.log_rho)


@pytest.mark.parametrize("k", [2, 3])
def test_distance_ties_keep_distinct_neighbors(k):
    X = np.array([[0, 0], [0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]])
    neighbors = compute_neighbors(X, k_max=k)
    expected = np.array([[0, 1, 1]] * 2 + [[1, 1, np.sqrt(2)]] * 4)[:, :k]
    np.testing.assert_allclose(neighbors.distances, expected)
    for i, row in enumerate(neighbors.indices):
        assert i not in row
        assert len(set(row)) == k
        np.testing.assert_allclose(neighbors.distances[i], [dist(X[i], X[j]) for j in row])

    result = knn_density(X, k, intrinsic_dim=2, neighbors=neighbors)
    assert result.neighbors is neighbors
    np.testing.assert_allclose(result.log_rho, np.log(k / (pi * expected[:, -1] ** 2)))


@pytest.mark.parametrize("X, k", [(np.zeros((4, 1)), 3), (np.array([[0], [0], [1]]), 1)])
def test_zero_kth_radius_rejected(X, k):
    with pytest.raises(ValueError, match="bằng 0"):
        knn_density(X, k, intrinsic_dim=1)


@pytest.mark.parametrize("scale", [1e-100, 1e100])
def test_density_stays_in_log_space(line_points, scale):
    # r^d sẽ tràn hoặc hụt miền biểu diễn nếu tính thể tích trực tiếp.
    d = 10
    reference = knn_density(line_points, k=2, intrinsic_dim=d)
    result = knn_density(scale * line_points, k=2, intrinsic_dim=d)
    np.testing.assert_allclose(result.log_rho, reference.log_rho - d * np.log(scale))


def test_log_unit_volume_when_gamma_would_overflow():
    X = np.array([[0.0], [1.0]])
    d = 400
    result = knn_density(X, k=1, intrinsic_dim=d)
    log_factorial = np.log(np.arange(1, 201)).sum()
    expected = log_factorial - 200 * np.log(pi)
    np.testing.assert_allclose(result.log_rho, [expected, expected])


def test_two_samples_with_supplied_dimension():
    result = knn_density(np.array([[0.0], [2.0]]), k=1, intrinsic_dim=1)
    np.testing.assert_allclose(result.log_rho, [np.log(1 / 4)] * 2)


@pytest.mark.parametrize("k", [0, -1, 4, 2.5, 2.0, True, np.bool_(True), np.nan, np.inf])
def test_invalid_k_rejected(line_points, k):
    with pytest.raises(ValueError, match="k phải"):
        knn_density(line_points, k, intrinsic_dim=1)


@pytest.mark.parametrize("d", [0, -1, np.nan, np.inf, True, "2", 1 + 0j, [2]])
def test_invalid_intrinsic_dimension_rejected(line_points, d):
    with pytest.raises(ValueError, match="intrinsic_dim"):
        knn_density(line_points, k=2, intrinsic_dim=d)


def test_explicit_dimension_validated_before_neighbor_search(line_points, monkeypatch):
    def unexpected_search(*args, **kwargs):
        pytest.fail("Không được tìm láng giềng khi intrinsic_dim không hợp lệ.")

    monkeypatch.setattr("src.density.compute_neighbors", unexpected_search)
    with pytest.raises(ValueError, match="intrinsic_dim"):
        knn_density(line_points, k=2, intrinsic_dim=np.nan)


def test_unrepresentable_log_density_rejected(line_points):
    with pytest.raises(ValueError, match="log_rho"):
        knn_density(line_points, k=2, intrinsic_dim=1e308)


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_nonfinite_points_rejected_even_with_precomputed_neighbors(line_points, value):
    neighbors = compute_neighbors(line_points, k_max=2)
    line_points[0, 0] = value
    with pytest.raises(ValueError):
        knn_density(line_points, k=2, intrinsic_dim=1, neighbors=neighbors)


@pytest.mark.parametrize(
    "field, index, value, message",
    [
        ("distances", (0, 2), np.inf, "hữu hạn"),
        ("distances", (0, 0), -1, "không âm"),
        ("distances", (0, 0), 5, "tăng dần"),
        ("indices", (0, 0), 0, "chính điểm"),
        ("indices", (0, 0), 4, "chỉ số nguyên"),
    ],
)
def test_invalid_precomputed_neighbor_values_rejected(line_points, field, index, value, message):
    neighbors = compute_neighbors(line_points, k_max=3)
    getattr(neighbors, field)[index] = value
    with pytest.raises(ValueError, match=message):
        knn_density(line_points, k=2, intrinsic_dim=1, neighbors=neighbors)


def test_precomputed_neighbor_arrays_must_align(line_points):
    neighbors = compute_neighbors(line_points, k_max=2)
    misaligned = NeighborGraph(neighbors.distances, neighbors.indices[:-1])
    with pytest.raises(ValueError, match="cùng dạng"):
        knn_density(line_points, k=2, intrinsic_dim=1, neighbors=misaligned)


def test_precomputed_neighbor_indices_must_be_unique(line_points):
    neighbors = compute_neighbors(line_points, k_max=3)
    neighbors.indices[0, 2] = neighbors.indices[0, 0]

    with pytest.raises(ValueError, match="lặp chỉ số"):
        knn_density(line_points, k=2, intrinsic_dim=1, neighbors=neighbors)


def test_precomputed_neighbor_count_must_cover_k_and_twonn(line_points):
    neighbors = compute_neighbors(line_points, k_max=1)
    with pytest.raises(ValueError, match="ít nhất 2 cột"):
        knn_density(line_points, k=2, intrinsic_dim=1, neighbors=neighbors)
    with pytest.raises(ValueError, match="ít nhất 2 cột"):
        knn_density(line_points, k=1, neighbors=neighbors)
    with pytest.raises(ValueError, match="TWO-NN"):
        knn_density(line_points[:2], k=1)


def test_precomputed_two_column_graph_supports_twonn_with_k_one(line_points, monkeypatch):
    neighbors = compute_neighbors(line_points, k_max=2)
    d = twonn(neighbors.distances)

    def unexpected_search(*args, **kwargs):
        pytest.fail("Không được tính lại đồ thị đã cung cấp.")

    monkeypatch.setattr("src.density.compute_neighbors", unexpected_search)
    result = knn_density(line_points, k=1, neighbors=neighbors)

    expected = np.log(1 / ((pi**(d / 2) / gamma(d / 2 + 1)) * neighbors.distances[:, 0] ** d))
    assert result.neighbors is neighbors
    assert result.intrinsic_dim == pytest.approx(d)
    np.testing.assert_array_equal(result.k_hat, np.ones(len(line_points), dtype=int))
    np.testing.assert_allclose(result.log_rho, expected)


def test_twonn_density_clustering_contract():
    X = np.random.default_rng(19).uniform(size=(128, 2))
    neighbors = compute_neighbors(X, k_max=2)
    d = twonn(neighbors.distances)
    cached = knn_density(X, k=1, intrinsic_dim=d, neighbors=neighbors)
    result = knn_density(X, k=np.int64(1))

    assert isinstance(result, get_type_hints(find_centers)["density"])
    assert result.intrinsic_dim == pytest.approx(d)
    assert result.neighbors.k_max == 2
    np.testing.assert_allclose(result.log_rho, cached.log_rho)

    # Các phép đọc dữ liệu mà Heuristic 1 cần từ DensityResult.
    g = result.log_rho - result.log_rho_err
    assert np.all(np.isfinite(g))
    for i, k_i in enumerate(result.k_hat):
        neighborhood = result.neighbors.indices[i, :k_i]
        assert neighborhood.size == k_i
        assert i not in neighborhood
        np.testing.assert_allclose(
            result.neighbors.distances[i, :k_i], np.linalg.norm(X[neighborhood] - X[i], axis=1)
        )
