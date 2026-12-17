"""Phân cụm DPA: tìm tâm (Heuristic 1), gán nhãn, điểm yên ngựa (Heuristic 2),
gộp theo Z và halo (Heuristic 3). Mục 2.1.2 đến 2.1.4 của bài.

Phụ trách: B.

Ký hiệu và các chỗ bài viết không khớp nhau: xem ``report/notation.md``.

Chia làm hai tầng để quét Z rẻ:

1. Không phụ thuộc Z, tính một lần rồi cache: ``find_centers`` → ``assign_labels`` → ``find_saddles``.
2. Phụ thuộc Z, chạy lại cho mỗi Z (0,5 đến 4,0 bước 0,1): ``merge_clusters`` → ``find_halo``.

Quy ước nhãn: cụm đánh số 0..C−1; halo là −1 (trùng với nhãn nhiễu của ground truth, tiện cho metrics.py).
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass

import numpy as np
from sklearn.metrics import pairwise_distances

from .density import DensityResult


@dataclass(frozen=True)
class PreliminaryClustering:
    """Kết quả trước khi gộp, không phụ thuộc Z.

    Attributes:
        g: mảng (N,), g_i = log ρ_i − ε_i.
        centers: mảng (C,) chỉ số các tâm, sắp theo g giảm dần; cụm c có tâm ``centers[c]``.
        labels: mảng (N,) nhãn sơ bộ 0..C−1.
        saddle_log_rho: mảng (C, C) đối xứng, log ρ_cc' tại yên ngựa; ``nan`` nếu hai cụm không tiếp xúc.
        saddle_err: mảng (C, C), ε_cc' tương ứng; ``nan`` nếu không tiếp xúc.
    """

    g: np.ndarray
    centers: np.ndarray
    labels: np.ndarray
    saddle_log_rho: np.ndarray
    saddle_err: np.ndarray


@dataclass(frozen=True)
class MergedClustering:
    """Kết quả sau khi gộp với một giá trị Z.

    Attributes:
        Z: giá trị Z đã dùng.
        labels: mảng (N,) nhãn cuối 0..K−1, mọi điểm đều được gán (dùng cho NMI_dpa).
        labels_halo: như ``labels`` nhưng điểm halo mang nhãn −1 (dùng cho NMI_halo, FNR/FPR_halo).
        centers: mảng (K,) chỉ số tâm của các cụm còn lại.
        topography: mảng (K, K) đối xứng; đường chéo là log ρ_c của đỉnh, ngoài chéo là log ρ_cc'
            của yên ngựa, ``nan`` nếu không tiếp xúc.
        topography_err: mảng (K, K), sai số tương ứng.
    """

    Z: float
    labels: np.ndarray
    labels_halo: np.ndarray
    centers: np.ndarray
    topography: np.ndarray
    topography_err: np.ndarray

    @property
    def n_clusters(self) -> int:
        """Số cụm sau khi gộp."""
        return len(self.centers)


def find_centers(density: DensityResult) -> tuple[np.ndarray, np.ndarray]:
    """Heuristic 1, Algorithm 1: tìm tâm cụm.

    i là tâm nếu (1) δ_i > r_{i,k̂_i}, tức không có điểm nào trong NN_i có g lớn hơn, và
    (2) i không thuộc NN_j của bất kỳ j nào có g_j > g_i.

    NN_i = ``neighbors.indices[i, :k_hat[i]]``. Hai điểm bằng g thì điểm có chỉ số nhỏ hơn được coi là
    cao hơn (``np.argsort(-g, kind="stable")``), để các điểm hoà không cùng thành tâm.

    Args:
        density: kết quả từ ``density.py``.

    Returns:
        (centers, g): chỉ số các tâm sắp theo g giảm dần, và mảng g (N,).
    """
    g = density.log_rho - density.log_rho_err
    order = np.argsort(-g, kind="stable")
    rank = np.empty(len(g), dtype=int)
    rank[order] = np.arange(len(g))
    is_center = np.ones(len(g), dtype=bool)

    for i in range(len(g)):
        neighbors = density.neighbors.indices[i, : density.k_hat[i]]
        higher = rank[neighbors] < rank[i]
        # Điều kiện 1 loại i; điều kiện 2 loại láng giềng thấp hơn i.
        if np.any(higher):
            is_center[i] = False
        is_center[neighbors[rank[neighbors] > rank[i]]] = False

    centers = order[is_center[order]]
    return centers, g


def assign_labels(
    density: DensityResult,
    centers: np.ndarray,
    g: np.ndarray,
    X: np.ndarray | None = None,
    metric: str = "euclidean",
) -> np.ndarray:
    """Gán mỗi điểm không phải tâm vào cụm của điểm gần nhất có g lớn hơn, xét theo g giảm dần.

    Args:
        density: kết quả từ ``density.py`` (cần ``neighbors``; điểm nào không có điểm g lớn hơn
            trong k_max láng giềng thì phải tìm thêm ngoài danh sách).
        centers: chỉ số các tâm từ ``find_centers``.
        g: mảng g từ ``find_centers``.
        X: dữ liệu (N, D), chỉ dùng cho những điểm phải tìm ngoài danh sách láng giềng.
        metric: độ đo khoảng cách, phải trùng với độ đo đã dùng để tạo ``neighbors``.

    Raises:
        ValueError: có điểm phải tìm ngoài danh sách láng giềng mà ``X`` là None.

    Returns:
        Mảng (N,) nhãn sơ bộ 0..C−1, cụm c ứng với ``centers[c]``.
    """
    order = np.argsort(-g, kind="stable")
    rank = np.empty(len(g), dtype=int)
    rank[order] = np.arange(len(g))
    labels = np.full(len(g), -1, dtype=int)
    labels[centers] = np.arange(len(centers))

    for i in order:
        if labels[i] >= 0:
            continue

        # Xét toàn bộ k_max cột, đã được xếp theo khoảng cách.
        neighbors = density.neighbors.indices[i]
        higher = neighbors[rank[neighbors] < rank[i]]
        if len(higher):
            parent = higher[0]
        else:
            if X is None:
                raise ValueError(
                    "Cần truyền X để tìm điểm có g lớn hơn nằm ngoài danh sách láng giềng."
                )
            candidates = order[: rank[i]]
            if not len(candidates):
                raise ValueError("centers phải chứa điểm có g lớn nhất.")
            # Một hàng khoảng cách mỗi lần: không tạo ma trận N × N.
            distances = pairwise_distances(X[i : i + 1], X[candidates], metric=metric)[0]
            parent = candidates[np.argmin(distances)]

        # Cha có hạng cao hơn nên đã được gán nhãn trước i.
        labels[i] = labels[parent]

    return labels


def find_border_points(density: DensityResult, labels: np.ndarray) -> np.ndarray:
    """Heuristic 2: tìm mọi điểm biên.

    i ∈ c là điểm biên với c' ≠ c nếu:
    (1) trong NN_i = ``neighbors.indices[i, :k_hat[i]]`` có điểm thuộc c'; gọi j là điểm gần i nhất
    trong số đó; và
    (2) trong NN_j = ``neighbors.indices[j, :k_hat[j]]``, điểm thuộc c đầu tiên chính là i
    (Algorithm 2, dòng 7). NN_j không có điểm nào thuộc c thì i không phải điểm biên.

    Một điểm có thể là biên với nhiều cụm. Xem ``report/notation.md`` mục 3, điểm (10), (11).

    Args:
        density: kết quả từ ``density.py``.
        labels: nhãn sơ bộ từ ``assign_labels``.

    Returns:
        Mảng int (M, 2), mỗi hàng là (i, c'). Không có điểm biên nào thì có dạng (0, 2).
    """
    found = []
    rows = density.neighbors.indices
    for i in range(len(labels)):
        own = labels[i]
        seen = {own}
        for j in rows[i, : density.k_hat[i]]:
            other = labels[j]
            if other in seen:
                continue
            # Chỉ xét điểm gần nhất của mỗi cụm khác, kể cả khi kiểm tra ngược thất bại.
            seen.add(other)
            nn_j = rows[j, : density.k_hat[j]]
            back = nn_j[labels[nn_j] == own]
            if len(back) and back[0] == i:
                found.append((i, other))

    return np.asarray(found, dtype=int).reshape(-1, 2)


def find_saddle_points(
    density: DensityResult,
    labels: np.ndarray,
    g: np.ndarray,
    border: np.ndarray | None = None,
) -> np.ndarray:
    """Chỉ số điểm yên ngựa giữa mọi cặp cụm: điểm biên có g lớn nhất của ``Border_cc'``.

    ``Border_cc'`` gồm điểm biên của c với c' và điểm biên của c' với c. Hai điểm bằng g thì
    điểm có chỉ số nhỏ hơn được chọn.

    Args:
        density: kết quả từ ``density.py``.
        labels: nhãn sơ bộ từ ``assign_labels``.
        g: mảng g.
        border: kết quả ``find_border_points`` nếu đã có; nếu None thì tự tính.

    Returns:
        Mảng int (C, C) đối xứng; ô (c, c') là chỉ số điểm yên ngựa, −1 nếu hai cụm không tiếp xúc
        (kể cả đường chéo).
    """
    n_clusters = int(labels.max()) + 1 if len(labels) else 0
    saddle = np.full((n_clusters, n_clusters), -1, dtype=int)
    if border is None:
        border = find_border_points(density, labels)
    # Border được duyệt theo chỉ số i tăng dần; stable giữ điểm nhỏ hơn khi g hoà.
    order = np.argsort(-g[border[:, 0]], kind="stable")
    for i, other in border[order]:
        own = labels[i]
        if saddle[own, other] < 0:
            saddle[own, other] = saddle[other, own] = i
    return saddle


def find_saddles(
    density: DensityResult, labels: np.ndarray, g: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Heuristic 2, Algorithm 2: tìm điểm biên và yên ngựa giữa mọi cặp cụm.

    i ∈ c là điểm biên với c' nếu điểm gần nhất j ∈ c' nằm trong r_{i,k̂_i} và i là điểm gần j
    nhất trong c. Yên ngựa giữa c và c' là điểm biên có g lớn nhất (``find_saddle_points``).

    Args:
        density: kết quả từ ``density.py``.
        labels: nhãn sơ bộ từ ``assign_labels``.
        g: mảng g.

    Returns:
        (saddle_log_rho, saddle_err): hai mảng (C, C) đối xứng, ``nan`` nếu không tiếp xúc.
    """
    saddle = find_saddle_points(density, labels, g)
    touching = saddle >= 0
    saddle_log_rho = np.where(touching, density.log_rho[np.maximum(saddle, 0)], np.nan)
    saddle_err = np.where(touching, density.log_rho_err[np.maximum(saddle, 0)], np.nan)
    return saddle_log_rho, saddle_err


def preliminary_clustering(
    density: DensityResult, X: np.ndarray | None = None, metric: str = "euclidean"
) -> PreliminaryClustering:
    """Chạy liên tiếp find_centers → assign_labels → find_saddles. Kết quả này cache được cho mọi Z."""
    centers, g = find_centers(density)
    labels = assign_labels(density, centers, g, X=X, metric=metric)
    saddle_log_rho, saddle_err = find_saddles(density, labels, g)
    return PreliminaryClustering(
        g=g,
        centers=centers,
        labels=labels,
        saddle_log_rho=saddle_log_rho,
        saddle_err=saddle_err,
    )


def merge_clusters(
    density: DensityResult, prelim: PreliminaryClustering, Z: float
) -> MergedClustering:
    """Heuristic 3, Algorithm 3: gộp các cụm không có ý nghĩa thống kê, rồi gán halo.

    Một cặp tiếp xúc (c, c') gộp được nếu log ρ_c − log ρ_cc' < Z·(ε_c + ε_cc') đúng với **một trong
    hai** đỉnh. Mỗi lần gộp cặp gộp được có log ρ_cc' cao nhất, rồi lặp tới khi không còn cặp nào.
    Cụm có đỉnh (log ρ) thấp hơn bị gộp vào cụm có đỉnh cao hơn (hoà thì giữ cụm chỉ số nhỏ);
    yên ngựa của cụm mới với cụm khác là yên ngựa cao nhất trong hai cụm thành phần, kèm sai số của nó.
    Các cụm còn lại giữ nguyên thứ tự và được đánh số lại 0..K−1. Không sửa các mảng trong ``prelim``.

    Không đọc lại X và không tính lại mật độ, nên quét Z chỉ tốn thời gian ở hàm này.

    Args:
        density: kết quả từ ``density.py`` (cần log_rho để xác định halo).
        prelim: kết quả từ ``preliminary_clustering``.
        Z: mức tin cậy thống kê.

    Returns:
        MergedClustering.
    """
    peak = density.log_rho[prelim.centers]
    peak_err = density.log_rho_err[prelim.centers]
    s = prelim.saddle_log_rho.copy()
    e = prelim.saddle_err.copy()
    labels = prelim.labels.copy()
    alive = np.ones(len(peak), dtype=bool)

    def can_merge(a, b):
        return (
            peak[a] - s[a, b] < Z * (peak_err[a] + e[a, b])
            or peak[b] - s[a, b] < Z * (peak_err[b] + e[a, b])
        )

    heap = []
    for a, b in zip(*np.nonzero(np.triu(~np.isnan(s), k=1))):
        if can_merge(a, b):
            heapq.heappush(heap, (-s[a, b], a, b))

    while heap:
        value, a, b = heapq.heappop(heap)
        # Bỏ mục cũ sau khi một cụm biến mất hoặc yên ngựa được thay thế.
        if not alive[a] or not alive[b] or s[a, b] != -value or not can_merge(a, b):
            continue
        high, low = (a, b) if peak[a] >= peak[b] else (b, a)
        alive[low] = False
        labels[labels == low] = high

        for k in np.flatnonzero(alive & ~np.isnan(s[low])):
            if k == high:
                continue
            if np.isnan(s[high, k]) or s[low, k] > s[high, k]:
                # Mật độ và sai số phải lấy từ cùng một yên ngựa.
                s[high, k] = s[k, high] = s[low, k]
                e[high, k] = e[k, high] = e[low, k]
                if can_merge(high, k):
                    # Chuẩn hoá thứ tự để phá hoà theo chỉ số cụm.
                    a_new, b_new = sorted((high, k))
                    heapq.heappush(heap, (-s[high, k], a_new, b_new))

    keep = np.flatnonzero(alive)
    labels = np.searchsorted(keep, labels)
    topography = s[np.ix_(keep, keep)]
    topography_err = e[np.ix_(keep, keep)]
    np.fill_diagonal(topography, peak[keep])
    np.fill_diagonal(topography_err, peak_err[keep])
    halo = find_halo(density.log_rho, labels, topography)
    return MergedClustering(
        Z=Z,
        labels=labels,
        labels_halo=np.where(halo, -1, labels),
        centers=prelim.centers[keep],
        topography=topography,
        topography_err=topography_err,
    )


def find_halo(log_rho: np.ndarray, labels: np.ndarray, topography: np.ndarray) -> np.ndarray:
    """Đánh dấu điểm halo: log ρ_i thấp hơn yên ngựa **cao nhất** của cụm chứa nó.

    Theo text mục 2.1.4 (Algorithm 3 ghi min, xem ``report/notation.md`` mục 3, điểm (5)).
    Cụm không tiếp xúc cụm nào thì không có halo.

    Args:
        log_rho: mảng (N,).
        labels: nhãn sau khi gộp.
        topography: ma trận topography sau khi gộp.

    Returns:
        Mảng bool (N,), True nếu là halo.
    """
    borders = np.where(np.isnan(topography), -np.inf, topography)
    np.fill_diagonal(borders, -np.inf)
    thresholds = np.max(borders, axis=1, initial=-np.inf)
    return log_rho < thresholds[labels]
