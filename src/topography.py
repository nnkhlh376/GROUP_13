"""Hình điểm biên và dendrogram topography (Hình 1C, 1E của bài). Mục 2.1.3 và 2.1.5.

Phụ trách: B.

Dendrogram dựng bằng single linkage theo d_cc' = max_i log ρ_i − log ρ_cc' (mục 2.1.5 của bài):
khác dendrogram thường, mỗi lá nằm ở độ cao log ρ của đỉnh cụm, mỗi nút gộp nằm ở độ cao log ρ
của yên ngựa nối hai nhánh, và khoảng cách theo trục x tỉ lệ với số điểm của cụm.
"""

from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import leaves_list, linkage


def cluster_colors(n_clusters: int) -> list:
    """Bảng màu cho ``n_clusters`` cụm, bỏ màu xám (dành cho nền và halo).

    Dùng chung cho dendrogram và hình gán nhãn để màu của một cụm khớp nhau giữa các panel.
    """
    import matplotlib.pyplot as plt

    if n_clusters <= 9:
        palette = [c for i, c in enumerate(plt.get_cmap("tab10").colors) if i != 7]
    else:
        palette = [c for i, c in enumerate(plt.get_cmap("tab20").colors) if i not in (14, 15)]
    return [palette[c % len(palette)] for c in range(n_clusters)]


def cluster_distances(topography: np.ndarray, max_log_rho: float) -> np.ndarray:
    """Khoảng cách giữa các cụm để dựng dendrogram: d_cc' = max_i log ρ_i − log ρ_cc'.

    Args:
        topography: ma trận (K, K) từ ``MergedClustering.topography``.
        max_log_rho: max của log ρ trên toàn bộ dữ liệu.

    Returns:
        Ma trận (K, K) đối xứng, đường chéo bằng 0; cặp không tiếp xúc nhận ``inf``.
    """
    topography = np.asarray(topography, dtype=np.float64)
    if topography.ndim != 2 or topography.shape[0] != topography.shape[1]:
        raise ValueError(f"topography phải là ma trận vuông, nhận {topography.shape}.")
    dist = np.where(np.isnan(topography), np.inf, max_log_rho - topography)
    np.fill_diagonal(dist, 0.0)
    return dist


def _single_linkage(topography: np.ndarray, max_log_rho: float) -> tuple[np.ndarray, float | None]:
    """Linkage của scipy (single) theo ``cluster_distances``.

    Bài không nói cách vẽ khi topography có nhiều thành phần không nối với nhau. Nhóm thay khoảng
    cách vô hạn của cặp không tiếp xúc bằng khoảng cách ứng với log ρ thấp hơn mọi đỉnh và yên ngựa
    1 đơn vị, để các thành phần đó vẫn được gộp ở đáy hình (vẽ nét đứt).

    Returns:
        (Z, bottom): ma trận linkage (K − 1, 4) và log ρ của mức đáy (None nếu không cần).
    """
    dist = cluster_distances(topography, max_log_rho)
    k = dist.shape[0]
    bottom = None
    if np.isinf(dist).any():
        bottom = float(np.nanmin(topography)) - 1.0
        dist[np.isinf(dist)] = max_log_rho - bottom
    iu = np.triu_indices(k, 1)
    return linkage(dist[iu], method="single"), bottom


def plot_dendrogram(
    topography: np.ndarray,
    populations: np.ndarray,
    max_log_rho: float,
    ax=None,
    log_population: bool = False,
    colors=None,
):
    """Vẽ dendrogram single linkage theo d_cc' (Hình 1E).

    Chiều cao nhánh tỉ lệ với mật độ đỉnh; khoảng cách theo trục x tỉ lệ với số điểm của cụm.
    Trục y là log ρ (bài vẽ F = −log ρ hướng xuống, cùng một hình). Nút nối hai thành phần không
    tiếp xúc nhau được vẽ nét đứt ở đáy hình.

    Args:
        topography: ma trận (K, K).
        populations: mảng (K,) số điểm mỗi cụm.
        max_log_rho: max của log ρ trên toàn bộ dữ liệu.
        ax: matplotlib Axes; nếu None thì tạo mới.
        log_population: True thì bề ngang tỉ lệ log(số điểm), dễ đọc khi các cụm chênh lệch nhiều.
        colors: danh sách K màu cho các lá; nếu None thì dùng ``cluster_colors(K)``.

    Returns:
        matplotlib Axes đã vẽ.
    """
    import matplotlib.pyplot as plt

    topography = np.asarray(topography, dtype=np.float64)
    populations = np.asarray(populations, dtype=np.float64)
    k = topography.shape[0]
    if populations.shape != (k,):
        raise ValueError(f"populations phải có dạng ({k},), nhận {populations.shape}.")
    if ax is None:
        _, ax = plt.subplots()
    if colors is None:
        colors = cluster_colors(k)

    widths = np.log(np.maximum(populations, 1.0)) + 1.0 if log_population else populations
    peaks = np.diag(topography)
    # Vị trí mỗi nút: lá 0..K−1 rồi các nút gộp K..2K−2, theo quy ước của scipy.
    x = np.empty(2 * k - 1)
    y = np.empty(2 * k - 1)
    y[:k] = peaks
    if k == 1:
        x[0] = widths[0] / 2
    else:
        Z, bottom = _single_linkage(topography, max_log_rho)
        order = leaves_list(Z)  # thứ tự lá không làm các nhánh cắt nhau
        left = np.concatenate([[0.0], np.cumsum(widths[order])[:-1]])
        x[order] = left + widths[order] / 2
        for m, (a, b, d, _) in enumerate(Z):
            a, b, node = int(a), int(b), k + m
            y[node] = max_log_rho - d
            x[node] = (x[a] + x[b]) / 2
            style = "--" if bottom is not None and np.isclose(y[node], bottom) else "-"
            ax.plot([x[a], x[a], x[b], x[b]], [y[a], y[node], y[node], y[b]],
                    color="k", ls=style, lw=1.2, zorder=1)

    ax.scatter(x[:k], y[:k], s=160, c=[colors[c] for c in range(k)], edgecolors="k", zorder=2)
    for c in range(k):
        ax.annotate(str(c), (x[c], y[c]), ha="center", va="center", fontsize=8, zorder=3)
    ax.set_xlim(0, widths.sum())
    ax.set_xlabel("log(số điểm)" if log_population else "số điểm")
    ax.set_ylabel(r"$\log\rho$")
    return ax


def plot_borders(
    X: np.ndarray,
    border: np.ndarray,
    saddle_points: np.ndarray,
    ax=None,
    max_background: int | None = 10000,
    random_state: int = 0,
):
    """Vẽ điểm biên và điểm yên ngựa giữa các cụm sơ bộ (Hình 1C), cho dữ liệu 2 chiều.

    Nền là dữ liệu màu xám, điểm biên (Heuristic 2) màu đen, điểm yên ngựa màu xanh có viền.

    Args:
        X: dữ liệu (N, 2).
        border: mảng (M, 2) từ ``clustering.find_border_points``; chỉ dùng cột 0 (chỉ số điểm).
        saddle_points: ma trận (C, C) từ ``clustering.find_saddle_points``; −1 là không tiếp xúc.
        ax: matplotlib Axes; nếu None thì tạo mới.
        max_background: số điểm nền tối đa được vẽ (lấy mẫu ngẫu nhiên cho nhẹ hình); None là vẽ hết.
        random_state: seed của phép lấy mẫu nền.

    Returns:
        matplotlib Axes đã vẽ.
    """
    import matplotlib.pyplot as plt

    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != 2:
        raise ValueError(f"plot_borders chỉ vẽ dữ liệu 2 chiều, nhận X có dạng {X.shape}.")
    if ax is None:
        _, ax = plt.subplots()

    background = np.arange(len(X))
    if max_background is not None and len(X) > max_background:
        background = np.random.default_rng(random_state).choice(len(X), max_background, replace=False)
    border_idx = np.unique(np.asarray(border, dtype=int).reshape(-1, 2)[:, 0])
    saddles = np.unique(saddle_points[saddle_points >= 0])

    ax.scatter(*X[background].T, s=1, color="0.75", rasterized=True, label="dữ liệu")
    ax.scatter(*X[border_idx].T, s=3, color="k", label=f"điểm biên ({border_idx.size})")
    ax.scatter(*X[saddles].T, s=18, facecolors="none", edgecolors="tab:blue", linewidths=1.2,
               label=f"yên ngựa ({saddles.size})")
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_xticks([])
    ax.set_yticks([])
    return ax


def plot_network(
    topography: np.ndarray, populations: np.ndarray, positions: np.ndarray | None = None, ax=None
):
    """Vẽ đồ thị mạng của topography (Hình 1F).

    Diện tích nút tỉ lệ với số điểm của cụm; độ dày cạnh tỉ lệ với log ρ tại yên ngựa.

    Args:
        topography: ma trận (K, K).
        populations: mảng (K,) số điểm mỗi cụm.
        positions: mảng (K, 2) toạ độ nút, ví dụ toạ độ tâm cụm với dữ liệu 2 chiều; nếu None thì tự xếp.
        ax: matplotlib Axes; nếu None thì tạo mới.

    Returns:
        matplotlib Axes đã vẽ.
    """
    raise NotImplementedError
