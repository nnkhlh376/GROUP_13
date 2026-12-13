"""Test cho topography.py: khoảng cách giữa cụm, dendrogram (Hình 1E) và hình điểm biên (Hình 1C, #12)."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest

from src.clustering import find_border_points, find_saddle_points, preliminary_clustering
from src.density import compute_neighbors, knn_density
from src.topography import cluster_colors, cluster_distances, plot_borders, plot_dendrogram

nan = np.nan

# Chuỗi 3 cụm 0 – 1 – 2 (cùng ví dụ tính tay ở test_clustering.py): đỉnh 10, 8, 5;
# yên ngựa (0,1) = 5, (1,2) = 4,7; (0,2) không tiếp xúc.
CHAIN = np.array([[10.0, 5.0, nan], [5.0, 8.0, 4.7], [nan, 4.7, 5.0]])


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def merge_lines(ax):
    """Mỗi nút gộp vẽ một đường gấp khúc 4 điểm; trả về (độ cao nút, kiểu nét)."""
    out = []
    for line in ax.get_lines():
        ys = line.get_ydata()
        out.append((round(float(ys[1]), 6), line.get_linestyle()))
    return sorted(out, reverse=True)


def test_cluster_distances():
    d = cluster_distances(CHAIN, max_log_rho=10.0)
    expected = np.array([[0.0, 5.0, np.inf], [5.0, 0.0, 5.3], [np.inf, 5.3, 0.0]])
    np.testing.assert_allclose(d, expected)
    np.testing.assert_array_equal(d, d.T)


def test_cluster_distances_rejects_non_square():
    with pytest.raises(ValueError):
        cluster_distances(np.zeros((2, 3)), 1.0)


def test_dendrogram_heights_are_peaks_and_saddles():
    ax = plot_dendrogram(CHAIN, populations=[100, 50, 20], max_log_rho=10.0)
    # Lá ở độ cao đỉnh; nút gộp ở độ cao yên ngựa: 0–1 tại 5, rồi (0,1)–2 tại 4,7 (single linkage).
    leaves = ax.collections[0].get_offsets()
    np.testing.assert_allclose(sorted(leaves[:, 1]), [5.0, 8.0, 10.0])
    assert merge_lines(ax) == [(5.0, "-"), (4.7, "-")]


def test_dendrogram_x_spacing_follows_population():
    pops = np.array([100, 50, 20])
    ax = plot_dendrogram(CHAIN, populations=pops, max_log_rho=10.0)
    x = ax.collections[0].get_offsets()[:, 0]
    # Mỗi lá nằm giữa đoạn có bề ngang bằng số điểm; tổng bề ngang = tổng số điểm.
    order = np.argsort(x)
    np.testing.assert_allclose(np.diff(x[order]), (pops[order][:-1] + pops[order][1:]) / 2)
    assert ax.get_xlim() == (0.0, pops.sum())


def test_dendrogram_disconnected_components_joined_at_bottom():
    topo = np.array([[3.0, nan], [nan, 2.0]])
    ax = plot_dendrogram(topo, populations=[10, 10], max_log_rho=3.0)
    # Không tiếp xúc: nối ở mức thấp hơn mọi log ρ 1 đơn vị, nét đứt.
    assert merge_lines(ax) == [(1.0, "--")]


def test_dendrogram_single_cluster():
    ax = plot_dendrogram(np.array([[2.0]]), populations=[5], max_log_rho=2.0)
    assert len(ax.get_lines()) == 0
    np.testing.assert_allclose(ax.collections[0].get_offsets(), [[2.5, 2.0]])


def test_dendrogram_rejects_wrong_population_shape():
    with pytest.raises(ValueError):
        plot_dendrogram(CHAIN, populations=[1, 2], max_log_rho=10.0)


def blobs(seed=0):
    rng = np.random.default_rng(seed)
    means = np.array([[0.0, 0.0], [6.0, 0.0], [3.0, 5.0]])
    return np.vstack([rng.normal(m, 1.0, size=(200, 2)) for m in means])


def test_plot_borders_marks_border_and_saddle_points():
    X = blobs()
    neighbors = compute_neighbors(X, 30)
    density = knn_density(X, 10, intrinsic_dim=2.0, neighbors=neighbors)
    prelim = preliminary_clustering(density, X)
    border = find_border_points(density, prelim.labels)
    saddle = find_saddle_points(density, prelim.labels, prelim.g, border=border)
    assert (saddle >= 0).any()

    ax = plot_borders(X, border, saddle, max_background=None)
    background, border_pts, saddle_pts = (c.get_offsets() for c in ax.collections)
    assert len(background) == len(X)
    np.testing.assert_allclose(border_pts, X[np.unique(border[:, 0])])
    np.testing.assert_allclose(saddle_pts, X[np.unique(saddle[saddle >= 0])])
    # Mọi yên ngựa là một điểm biên.
    assert set(np.unique(saddle[saddle >= 0])) <= set(border[:, 0])


def test_plot_borders_subsamples_background():
    X = blobs()
    ax = plot_borders(X, np.empty((0, 2), dtype=int), np.full((1, 1), -1), max_background=100)
    assert len(ax.collections[0].get_offsets()) == 100


def test_plot_borders_requires_2d_data():
    with pytest.raises(ValueError):
        plot_borders(np.zeros((5, 3)), np.empty((0, 2), dtype=int), np.full((1, 1), -1))


@pytest.mark.parametrize("n", [1, 8, 9, 12, 40])
def test_cluster_colors_have_no_grey(n):
    colors = cluster_colors(n)
    assert len(colors) == n
    assert all(not (c[0] == c[1] == c[2]) for c in colors)
    assert len(set(colors)) == min(n, 9 if n <= 9 else 18)
