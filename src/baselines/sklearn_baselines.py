"""BayesianGaussianMixture, SpectralClustering, HDBSCAN của scikit-learn (baseline cho Hình 6).

Phụ trách: C.

Theo mục 3.4 của bài: mỗi phương pháp chỉ quét **một** tham số, các tham số khác để mặc định.

| Phương pháp | Tham số quét | Ghi chú |
| --- | --- | --- |
| Spectral | số cụm ``n_clusters`` | |
| BayesianGMM | ``weight_concentration_prior`` | prior kiểu Dirichlet process |
| HDBSCAN | ``min_cluster_size`` | ``min_samples`` = ``min_cluster_size`` (mặc định) |

Khác biệt so với bài (ghi vào phần sai lệch của báo cáo):

1. **HDBSCAN:** bài dùng thư viện ``hdbscan``, không có trong danh sách thư viện được phép; dùng
   ``sklearn.cluster.HDBSCAN``. Khi ``min_samples=None`` sklearn cũng lấy bằng ``min_cluster_size``.
2. **Spectral:** mặc định của sklearn là ``affinity="rbf"``, cần ma trận N×N dày (11 GB với SPIR2,
   xem ``report/benchmark.md``). Dùng ``affinity="nearest_neighbors"`` (đồ thị kNN thưa,
   ``n_neighbors=10`` là mặc định của sklearn cho affinity này).
3. **BayesianGMM:** mặc định ``n_components=1`` sẽ luôn ra 1 cụm, nên bài chắc chắn đã đặt giá trị
   khác nhưng không ghi. Nhóm chọn ``n_components=20`` làm số cụm tối đa; Dirichlet process tự tắt
   các thành phần thừa.

Nhãn trả về: cụm 0..K−1; riêng HDBSCAN có −1 là noise (tính NMI với ``drop_pred_noise=True``).
"""

from __future__ import annotations

import numpy as np
from sklearn.cluster import HDBSCAN, SpectralClustering
from sklearn.mixture import BayesianGaussianMixture

BGMM_N_COMPONENTS = 20
"""Số thành phần tối đa của BayesianGMM (bài không ghi; nhóm tự chọn)."""

SPECTRAL_N_NEIGHBORS = 10
"""Số láng giềng của đồ thị kNN thưa cho Spectral (mặc định của sklearn)."""


def _check_X(X) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] < 2:
        raise ValueError(f"X phải có dạng (N, D) với N ≥ 2, nhận {X.shape}.")
    return X


def spectral(X, n_clusters: int, n_neighbors: int = SPECTRAL_N_NEIGHBORS, random_state: int = 0) -> np.ndarray:
    """SpectralClustering với đồ thị kNN thưa (không tạo ma trận N×N)."""
    model = SpectralClustering(
        n_clusters=n_clusters,
        affinity="nearest_neighbors",
        n_neighbors=n_neighbors,
        random_state=random_state,
        n_jobs=-1,
    )
    return model.fit_predict(_check_X(X))


def bayesian_gmm(
    X,
    weight_concentration_prior: float,
    n_components: int = BGMM_N_COMPONENTS,
    random_state: int = 0,
) -> np.ndarray:
    """BayesianGaussianMixture với prior Dirichlet process.

    Nhãn được đánh số lại thành 0..K−1 theo thứ tự xuất hiện, vì nhiều thành phần bị tắt nên chỉ số
    gốc của sklearn không liên tục.
    """
    if weight_concentration_prior <= 0:
        raise ValueError(f"weight_concentration_prior phải dương, nhận {weight_concentration_prior}.")
    model = BayesianGaussianMixture(
        n_components=n_components,
        weight_concentration_prior_type="dirichlet_process",
        weight_concentration_prior=weight_concentration_prior,
        random_state=random_state,
    )
    raw = model.fit_predict(_check_X(X))
    _, labels = np.unique(raw, return_inverse=True)
    return labels


def hdbscan(X, min_cluster_size: int) -> np.ndarray:
    """HDBSCAN của sklearn; ``min_samples`` để mặc định (= ``min_cluster_size``). Noise là −1."""
    if min_cluster_size < 2:
        raise ValueError(f"min_cluster_size phải ≥ 2, nhận {min_cluster_size}.")
    return HDBSCAN(min_cluster_size=min_cluster_size).fit_predict(_check_X(X))
