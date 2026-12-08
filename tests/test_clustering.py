"""Test cho Heuristic 1, bước gán nhãn sơ bộ (issue #11) và Heuristic 2 (issue #12).

``compute_neighbors`` và ``knn_density`` (#9) chưa có nên mật độ ở đây được tạo giả bằng scikit-learn.
Các hàm ``reference_*`` là bản vét cạn bám sát định nghĩa (ma trận N×N), chỉ dùng cho N nhỏ.
Muốn tự cài đặt thì đừng đọc chúng trước.
"""

import numpy as np
import pytest
from sklearn.metrics import pairwise_distances
from sklearn.neighbors import NearestNeighbors

from src.clustering import (
    assign_labels,
    find_border_points,
    find_centers,
    find_saddles,
    preliminary_clustering,
)
from src.density import DensityResult, NeighborGraph


def make_density(X, k_max, k_hat=None, log_rho=None, err=None, metric="euclidean"):
    """DensityResult giả; mặc định log ρ là mật độ kNN 2 chiều với k = k_hat."""
    n = len(X)
    nn = NearestNeighbors(n_neighbors=k_max + 1, metric=metric).fit(X)
    distances, indices = nn.kneighbors(X)
    distances, indices = distances[:, 1:], indices[:, 1:]
    k_hat = np.full(n, k_max) if k_hat is None else np.asarray(k_hat)
    if log_rho is None:
        r_k = distances[np.arange(n), k_hat - 1]
        log_rho = np.log(k_hat) - np.log(np.pi * r_k**2)
    err = 1 / np.sqrt(k_hat) if err is None else np.asarray(err)
    return DensityResult(
        log_rho=np.asarray(log_rho, dtype=float),
        log_rho_err=np.asarray(err, dtype=float),
        k_hat=k_hat,
        neighbors=NeighborGraph(distances, indices),
        intrinsic_dim=2.0,
        method="knn",
    )


def blobs(seed=0):
    rng = np.random.default_rng(seed)
    means = np.array([[0.0, 0.0], [6.0, 0.0], [3.0, 5.0]])
    return np.vstack([rng.normal(m, 1.0, size=(100, 2)) for m in means])


def noisy_density(X, k_max, seed):
    """k_hat và sai số không đều, giống tình huống của PAk."""
    rng = np.random.default_rng(seed)
    k_hat = rng.integers(2, k_max + 1, size=len(X))
    err = rng.uniform(0.05, 0.8, size=len(X))
    return make_density(X, k_max, k_hat=k_hat, err=err)


def ranks(g):
    order = np.argsort(-g, kind="stable")
    rank = np.empty(len(g), dtype=int)
    rank[order] = np.arange(len(g))
    return order, rank


def reference_centers(density):
    g = density.log_rho - density.log_rho_err
    order, rank = ranks(g)
    nn = [set(row[:k]) for row, k in zip(density.neighbors.indices, density.k_hat)]
    return [
        i
        for i in order
        if all(rank[j] > rank[i] for j in nn[i])
        and not any(i in nn[j] for j in order[: rank[i]])
    ]


def reference_labels(X, centers, g):
    order, rank = ranks(g)
    D = pairwise_distances(X)
    labels = np.full(len(X), -1)
    labels[centers] = np.arange(len(centers))
    for i in order:
        if labels[i] < 0:
            higher = order[: rank[i]]
            labels[i] = labels[higher[np.argmin(D[i, higher])]]
    return labels


# Ví dụ tính tay trên đường thẳng. Điểm 2 qua điều kiện (1) (láng giềng duy nhất của nó thấp hơn)
# nhưng nằm trong NN của điểm 0 cao hơn, nên bị điều kiện (2) loại.
LINE_X = np.array([[0.0], [3.0], [4.0], [10.0], [11.0]])


def line_density():
    return make_density(
        LINE_X, k_max=4, k_hat=[2, 1, 1, 1, 1], log_rho=[5, 1, 3, 4, 2], err=[0, 0, 0, 0, 0]
    )


def test_line_centers():
    centers, g = find_centers(line_density())
    np.testing.assert_array_equal(g, [5, 1, 3, 4, 2])
    np.testing.assert_array_equal(centers, [0, 3])


def test_line_labels():
    density = line_density()
    centers, g = find_centers(density)
    np.testing.assert_array_equal(assign_labels(density, centers, g), [0, 0, 0, 1, 1])


def test_g_subtracts_error():
    # Điểm 0 có log ρ lớn nhất nhưng sai số lớn, nên thua điểm 1.
    density = make_density(np.array([[0.0], [1.0]]), k_max=1, log_rho=[3, 2], err=[2, 0.1])
    centers, g = find_centers(density)
    np.testing.assert_allclose(g, [1.0, 1.9])
    np.testing.assert_array_equal(centers, [1])


@pytest.mark.parametrize("seed", range(5))
def test_centers_match_reference(seed):
    density = noisy_density(blobs(seed), k_max=12, seed=seed)
    centers, _ = find_centers(density)
    np.testing.assert_array_equal(centers, reference_centers(density))


@pytest.mark.parametrize("k_max", [8, 30])
@pytest.mark.parametrize("seed", range(5))
def test_labels_match_reference(seed, k_max):
    X = blobs(seed)
    density = noisy_density(X, k_max=k_max, seed=seed)
    centers, g = find_centers(density)
    labels = assign_labels(density, centers, g, X)
    np.testing.assert_array_equal(labels, reference_labels(X, centers, g))


@pytest.mark.parametrize(
    "metric, expected", [("euclidean", [0, 1, 1, 1]), ("manhattan", [0, 1, 0, 0])]
)
def test_search_outside_neighbor_list(metric, expected):
    # Điểm 2 nằm trong NN của tâm 0 nên không phải tâm, nhưng láng giềng duy nhất của nó (điểm 3)
    # thấp hơn, nên phải tìm trên X. Tâm gần nó nhất khác nhau theo độ đo.
    X = np.array([[-5.0, 0.0], [3.0, 3.0], [0.0, 0.0], [0.1, 0.0]])
    density = make_density(X, k_max=1, log_rho=[5, 4, 3, 1], err=[0, 0, 0, 0], metric=metric)
    centers, g = find_centers(density)
    np.testing.assert_array_equal(centers, [0, 1])
    np.testing.assert_array_equal(assign_labels(density, centers, g, X, metric=metric), expected)
    with pytest.raises(ValueError):
        assign_labels(density, centers, g)


def test_invariants():
    X = blobs()
    density = make_density(X, k_max=10)
    centers, g = find_centers(density)
    labels = assign_labels(density, centers, g, X)
    assert centers[0] == np.argmax(g)
    assert np.all(np.diff(g[centers]) <= 0)
    np.testing.assert_array_equal(labels[centers], np.arange(len(centers)))
    np.testing.assert_array_equal(np.unique(labels), np.arange(len(centers)))


def test_ties():
    # Mọi điểm bằng g: điểm chỉ số nhỏ được coi là cao hơn, không được thành toàn tâm.
    X = np.arange(6, dtype=float)[:, None]
    density = make_density(X, k_max=2, log_rho=np.zeros(6), err=np.zeros(6))
    centers, g = find_centers(density)
    np.testing.assert_array_equal(centers, [0])
    np.testing.assert_array_equal(assign_labels(density, centers, g, X), np.zeros(6))


# ---------- Heuristic 2 (issue #12) ----------

# Hai cụm trên một đường thẳng và một cụm thứ ba ở rất xa.
# Điểm 1 thấy điểm 3 (cụm khác) trong lân cận, nhưng điểm cụm 0 gần điểm 3 nhất là điểm 2,
# nên điểm 1 không phải điểm biên dù g của nó cao hơn.
BORDER_X = np.array([[0.0], [1.0], [2.1], [3.0], [4.2], [5.5], [100.0], [101.0], [102.5]])
BORDER_LABELS = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2])
BORDER_LOG_RHO = [5, 4, 2, 1, 3, 6, 1, 1, 1]
BORDER_ERR = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.1, 0.1, 0.1]


def border_density():
    return make_density(
        BORDER_X, k_max=5, k_hat=[2, 3, 2, 2, 2, 2, 2, 2, 2],
        log_rho=BORDER_LOG_RHO, err=BORDER_ERR,
    )


def pairs(border):
    return {(int(i), int(c)) for i, c in border}


def reference_border(density, labels):
    found = set()
    rows = density.neighbors.indices
    for i in range(len(labels)):
        nn = rows[i, : density.k_hat[i]]
        for other in set(labels[nn]) - {labels[i]}:
            j = next(j for j in nn if labels[j] == other)
            back = [m for m in rows[j] if labels[m] == labels[i]]
            if back and back[0] == i:
                found.add((i, int(other)))
    return found


def reference_saddles(density, labels, g):
    n_clusters = labels.max() + 1
    log_rho = np.full((n_clusters, n_clusters), np.nan)
    err = np.full((n_clusters, n_clusters), np.nan)
    best = {}
    for i, other in reference_border(density, labels):
        key = frozenset((int(labels[i]), other))
        if key not in best or g[i] > g[best[key]]:
            best[key] = i
    for key, i in best.items():
        a, b = key
        log_rho[a, b] = log_rho[b, a] = density.log_rho[i]
        err[a, b] = err[b, a] = density.log_rho_err[i]
    return log_rho, err


def test_line_border_points():
    border = find_border_points(border_density(), BORDER_LABELS)
    assert border.shape == (2, 2)
    assert pairs(border) == {(2, 1), (3, 0)}


def test_line_saddles():
    density = border_density()
    g = density.log_rho - density.log_rho_err
    log_rho, err = find_saddles(density, BORDER_LABELS, g)
    # Yên ngựa 0–1 là điểm 2 (g = 1,7 > 0,6 của điểm 3). Cụm 2 không tiếp xúc cụm nào.
    nan = np.nan
    np.testing.assert_allclose(log_rho, [[nan, 2, nan], [2, nan, nan], [nan, nan, nan]])
    np.testing.assert_allclose(err, [[nan, 0.3, nan], [0.3, nan, nan], [nan, nan, nan]])


def test_single_cluster_has_no_border():
    density = border_density()
    labels = np.zeros(len(BORDER_X), dtype=int)
    assert find_border_points(density, labels).shape == (0, 2)
    log_rho, err = find_saddles(density, labels, density.log_rho - density.log_rho_err)
    assert log_rho.shape == err.shape == (1, 1)
    assert np.isnan(log_rho).all() and np.isnan(err).all()


@pytest.mark.parametrize("k_max", [8, 30])
@pytest.mark.parametrize("seed", range(5))
def test_saddles_match_reference(seed, k_max):
    X = blobs(seed)
    density = noisy_density(X, k_max=k_max, seed=seed)
    centers, g = find_centers(density)
    labels = assign_labels(density, centers, g, X)
    assert pairs(find_border_points(density, labels)) == reference_border(density, labels)
    log_rho, err = find_saddles(density, labels, g)
    expected_log_rho, expected_err = reference_saddles(density, labels, g)
    np.testing.assert_allclose(log_rho, expected_log_rho)
    np.testing.assert_allclose(err, expected_err)


def test_preliminary_clustering():
    X = blobs()
    density = make_density(X, k_max=10)
    result = preliminary_clustering(density, X)
    centers, g = find_centers(density)
    labels = assign_labels(density, centers, g, X)
    np.testing.assert_array_equal(result.g, g)
    np.testing.assert_array_equal(result.centers, centers)
    np.testing.assert_array_equal(result.labels, labels)
    log_rho, err = find_saddles(density, labels, g)
    np.testing.assert_allclose(result.saddle_log_rho, log_rho)
    np.testing.assert_allclose(result.saddle_err, err)
