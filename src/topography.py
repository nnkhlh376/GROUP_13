"""Dendrogram và đồ thị topography (Hình 1E, 1F của bài).

Phụ trách: B.

BẢN NHÁP INTERFACE (issue #3), cần cả nhóm duyệt. Mục 2.1.5 của bài.
"""

from __future__ import annotations

import numpy as np


def cluster_distances(topography: np.ndarray, max_log_rho: float) -> np.ndarray:
    """Khoảng cách giữa các cụm để dựng dendrogram: d_cc' = max_i log ρ_i − log ρ_cc'.

    Args:
        topography: ma trận (K, K) từ ``MergedClustering.topography``.
        max_log_rho: max của log ρ trên toàn bộ dữ liệu.

    Returns:
        Ma trận (K, K) đối xứng, đường chéo bằng 0; cặp không tiếp xúc nhận ``inf``.
    """
    raise NotImplementedError


def plot_dendrogram(topography: np.ndarray, populations: np.ndarray, max_log_rho: float, ax=None):
    """Vẽ dendrogram single linkage theo d_cc' (Hình 1E).

    Chiều cao nhánh tỉ lệ với mật độ đỉnh; khoảng cách theo trục x tỉ lệ với số điểm của cụm.

    Args:
        topography: ma trận (K, K).
        populations: mảng (K,) số điểm mỗi cụm.
        max_log_rho: max của log ρ trên toàn bộ dữ liệu.
        ax: matplotlib Axes; nếu None thì tạo mới.

    Returns:
        matplotlib Axes đã vẽ.
    """
    raise NotImplementedError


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
