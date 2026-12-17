"""Test cho Heuristic 1, bước gán nhãn sơ bộ (issue #11) và Heuristic 2 (#12), Heuristic 3 và halo (#13).

Mật độ ở đây được tạo giả bằng scikit-learn để chủ động chọn log ρ, ε và k̂ cho từng trường hợp;
test với ``compute_neighbors`` và ``knn_density`` (#9) thật nằm trong ``tests/test_model.py``.
Các hàm ``reference_*`` là bản vét cạn bám sát định nghĩa (ma trận N×N), chỉ dùng cho N nhỏ.
Muốn tự cài đặt thì đừng đọc chúng trước.
"""

import numpy as np
import pytest
from sklearn.metrics import pairwise_distances
from sklearn.neighbors import NearestNeighbors

from src.clustering import (
    PreliminaryClustering,
    assign_labels,
    find_border_points,
    find_centers,
    find_halo,
    find_saddle_points,
    find_saddles,
    merge_clusters,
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
            back = [m for m in rows[j, : density.k_hat[j]] if labels[m] == labels[i]]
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


def test_border_back_check_uses_k_hat_of_j():
    """Điều kiện (2) của Heuristic 2 chỉ xét k̂_j láng giềng của j (Algorithm 2, dòng 7).

    i = 0 là điểm của cụm 0 gần j = 1 nhất và j ∈ NN_i, nhưng k̂_j = 2 láng giềng đầu của j
    (điểm 2, 3) đều thuộc cụm 1, nên i không phải điểm biên, dù xét cả k_max cột thì có.
    """
    X = np.array([[0.0], [1.0], [1.5], [1.6]])
    labels = np.array([0, 1, 1, 1])
    density = make_density(X, k_max=3, k_hat=[1, 2, 2, 2])
    assert pairs(find_border_points(density, labels)) == set()
    # Đối chứng: k̂_j = 3 thì i ∈ NN_j, cả i và j đều là điểm biên.
    density = make_density(X, k_max=3, k_hat=[1, 3, 2, 2])
    assert pairs(find_border_points(density, labels)) == {(0, 1), (1, 0)}


def test_line_saddles():
    density = border_density()
    g = density.log_rho - density.log_rho_err
    log_rho, err = find_saddles(density, BORDER_LABELS, g)
    # Yên ngựa 0–1 là điểm 2 (g = 1,7 > 0,6 của điểm 3). Cụm 2 không tiếp xúc cụm nào.
    nan = np.nan
    np.testing.assert_allclose(log_rho, [[nan, 2, nan], [2, nan, nan], [nan, nan, nan]])
    np.testing.assert_allclose(err, [[nan, 0.3, nan], [0.3, nan, nan], [nan, nan, nan]])


def test_line_saddle_points():
    density = border_density()
    g = density.log_rho - density.log_rho_err
    saddle = find_saddle_points(density, BORDER_LABELS, g)
    # Yên ngựa 0–1 là điểm 2; các ô còn lại (kể cả đường chéo) là −1.
    np.testing.assert_array_equal(saddle, [[-1, 2, -1], [2, -1, -1], [-1, -1, -1]])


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

    border = find_border_points(density, labels)
    saddle = find_saddle_points(density, labels, g, border=border)
    np.testing.assert_array_equal(saddle, saddle.T)
    np.testing.assert_array_equal(saddle, find_saddle_points(density, labels, g))
    touching = saddle >= 0
    # Mỗi yên ngựa là một điểm biên của đúng cặp cụm đó, và cho đúng giá trị của find_saddles.
    border_pairs = pairs(border)
    for a, b in zip(*np.nonzero(touching)):
        i = saddle[a, b]
        assert labels[i] in (a, b)
        assert (int(i), int(b if labels[i] == a else a)) in border_pairs
    np.testing.assert_array_equal(touching, ~np.isnan(log_rho))
    np.testing.assert_allclose(log_rho[touching], density.log_rho[saddle[touching]])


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


# ---------- Heuristic 3 và halo (issue #13) ----------

# Ví dụ tính tay: 3 cụm xếp thành chuỗi 0 – 1 – 2, mọi sai số bằng 0,2.
# Đỉnh: 10, 8, 5. Yên ngựa: (0,1) = 5; (1,2) = 4,7; (0,2) không tiếp xúc.
nan = np.nan


def chain():
    log_rho = [10, 8, 5, 7, 6, 4, 3, 2]
    density = make_density(
        np.arange(8, dtype=float)[:, None], k_max=1, log_rho=log_rho, err=np.full(8, 0.2)
    )
    prelim = PreliminaryClustering(
        g=density.log_rho - density.log_rho_err,
        centers=np.array([0, 1, 2]),
        labels=np.array([0, 1, 2, 0, 1, 2, 0, 1]),
        saddle_log_rho=np.array([[nan, 5, nan], [5, nan, 4.7], [nan, 4.7, nan]]),
        saddle_err=np.array([[nan, 0.2, nan], [0.2, nan, 0.2], [nan, 0.2, nan]]),
    )
    return density, prelim


@pytest.mark.parametrize(
    "Z, centers, labels, labels_halo, topography",
    [
        # Z = 0,5: ngưỡng 0,2. Không cặp nào gộp.
        (0.5, [0, 1, 2], [0, 1, 2, 0, 1, 2, 0, 1], [0, 1, 2, 0, 1, -1, -1, -1],
         [[10, 5, nan], [5, 8, 4.7], [nan, 4.7, 5]]),
        # Z = 1: ngưỡng 0,4. Đỉnh 2 chỉ cao hơn yên ngựa 0,3 nên cụm 2 gộp vào cụm 1.
        (1.0, [0, 1], [0, 1, 1, 0, 1, 1, 0, 1], [0, 1, 1, 0, 1, -1, -1, -1],
         [[10, 5], [5, 8]]),
        # Z = 20: gộp hết. Chỉ còn một cụm nên không có halo.
        (20.0, [0], [0] * 8, [0] * 8, [[10]]),
    ],
)
def test_merge_chain(Z, centers, labels, labels_halo, topography):
    density, prelim = chain()
    result = merge_clusters(density, prelim, Z)
    assert result.Z == Z
    assert result.n_clusters == len(centers)
    np.testing.assert_array_equal(result.centers, centers)
    np.testing.assert_array_equal(result.labels, labels)
    np.testing.assert_array_equal(result.labels_halo, labels_halo)
    np.testing.assert_allclose(result.topography, topography)
    expected_err = np.where(np.isnan(topography), nan, 0.2)
    np.testing.assert_allclose(result.topography_err, expected_err)


def test_merge_does_not_modify_input():
    density, prelim = chain()
    before = [a.copy() for a in (prelim.labels, prelim.centers, prelim.saddle_log_rho, prelim.saddle_err)]
    merge_clusters(density, prelim, 20.0)
    after = (prelim.labels, prelim.centers, prelim.saddle_log_rho, prelim.saddle_err)
    for old, new in zip(before, after):
        np.testing.assert_array_equal(old, new)
    assert merge_clusters(density, prelim, 0.5).n_clusters == 3


def test_halo_uses_highest_saddle():
    topography = np.array([[10, 5, nan, nan], [5, 8, 4.7, nan], [nan, 4.7, 6, nan], [nan, nan, nan, 3]])
    log_rho = np.array([4.8, 5.0, 4.8, 4.6, -100.0])
    labels = np.array([1, 1, 2, 2, 3])  # cụm 3 không tiếp xúc ai
    halo = find_halo(log_rho, labels, topography)
    assert halo.dtype == bool
    np.testing.assert_array_equal(halo, [True, False, False, True, False])


def reference_merge(density, prelim, Z):
    """Vét cạn: mỗi vòng quét mọi cặp, gộp cặp gộp được có yên ngựa cao nhất."""
    peak = density.log_rho[prelim.centers]
    peak_err = density.log_rho_err[prelim.centers]
    s, e = prelim.saddle_log_rho.copy(), prelim.saddle_err.copy()
    labels = prelim.labels.copy()
    alive = list(range(len(peak)))
    while True:
        ok = [
            (s[a, b], a, b)
            for n, a in enumerate(alive)
            for b in alive[n + 1:]
            if not np.isnan(s[a, b])
            and any(peak[c] - s[a, b] < Z * (peak_err[c] + e[a, b]) for c in (a, b))
        ]
        if not ok:
            break
        _, a, b = max(ok, key=lambda t: t[0])
        high, low = (a, b) if peak[a] >= peak[b] else (b, a)
        for k in alive:
            if k not in (high, low) and not np.isnan(s[low, k]):
                if np.isnan(s[high, k]) or s[low, k] > s[high, k]:
                    s[high, k] = s[k, high] = s[low, k]
                    e[high, k] = e[k, high] = e[low, k]
        labels[labels == low] = high
        alive.remove(low)
    topography = s[np.ix_(alive, alive)]
    np.fill_diagonal(topography, peak[alive])
    return prelim.centers[alive], np.searchsorted(alive, labels), topography


@pytest.mark.parametrize("Z", [0.0, 0.5, 1.0, 2.0, 4.0])
@pytest.mark.parametrize("seed", range(5))
def test_merge_matches_reference(seed, Z):
    X = blobs(seed)
    density = noisy_density(X, k_max=12, seed=seed)
    prelim = preliminary_clustering(density, X)
    result = merge_clusters(density, prelim, Z)
    centers, labels, topography = reference_merge(density, prelim, Z)
    np.testing.assert_array_equal(result.centers, centers)
    np.testing.assert_array_equal(result.labels, labels)
    np.testing.assert_allclose(result.topography, topography)
    halo = find_halo(density.log_rho, result.labels, result.topography)
    np.testing.assert_array_equal(result.labels_halo, np.where(halo, -1, result.labels))
