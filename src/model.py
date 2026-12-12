"""Lớp DPA tích hợp toàn bộ pipeline.

Phụ trách: B.

API theo kiểu scikit-learn (``fit``, ``fit_predict``, thuộc tính có dấu ``_`` sau tên) để notebook
gọi DPA giống các baseline. Ví dụ::

    model = DPA(Z=1.5).fit(X)
    model.labels_          # nhãn không halo, cho NMI_dpa
    model.labels_halo_     # halo = -1, cho NMI_halo
    for Z in np.arange(0.5, 4.01, 0.1):
        model.set_Z(Z)     # chỉ chạy lại bước gộp, không tính lại mật độ
"""

from __future__ import annotations

import numpy as np

from .clustering import merge_clusters, preliminary_clustering
from .density import D_THR_DEFAULT, compute_neighbors, knn_density, pak_density
from .intrinsic_dimension import twonn


class DPA:
    """Density Peak Advanced (d'Errico et al., 2021).

    Args:
        Z: mức tin cậy thống kê của Heuristic 3; tham số tự do duy nhất của DPA.
        density: ``"pak"`` (DPA đầy đủ) hoặc ``"knn"`` (k cố định, cho ablation EXP03).
        k: số láng giềng khi ``density="knn"``; bỏ qua khi dùng PAk.
        k_max: số láng giềng lưu mỗi điểm, điều chỉnh theo k và kích thước dữ liệu.
        D_thr: ngưỡng kiểm định của PAk.
        intrinsic_dim: số chiều nội tại; nếu None thì ước lượng bằng TWO-NN.
        metric: độ đo khoảng cách.

    Attributes (có sau ``fit``):
        density_: DensityResult.
        prelim_: PreliminaryClustering, cache để đổi Z.
        result_: MergedClustering ứng với Z hiện tại.
        intrinsic_dim_: số chiều nội tại đã dùng.
        labels_: mảng (N,) nhãn cuối, không có halo.
        labels_halo_: mảng (N,) nhãn cuối, halo = −1.
        centers_: chỉ số các tâm cụm.
        topography_: ma trận topography (K, K).
        n_clusters_: số cụm.
    """

    def __init__(
        self,
        Z: float = 1.5,
        density: str = "pak",
        k: int | None = None,
        k_max: int = 1000,
        D_thr: float = D_THR_DEFAULT,
        intrinsic_dim: float | None = None,
        metric: str = "euclidean",
    ):
        self.Z = Z
        self.density = density
        self.k = k
        self.k_max = k_max
        self.D_thr = D_thr
        self.intrinsic_dim = intrinsic_dim
        self.metric = metric

    def fit(self, X: np.ndarray) -> "DPA":
        """Chạy toàn bộ pipeline với ``self.Z``.

        kNN → TWO-NN → mật độ → Heuristic 1, 2 (cache vào ``prelim_``) → Heuristic 3 và halo.

        Args:
            X: dữ liệu (N, D).

        Returns:
            self.
        """
        if self.density not in ("pak", "knn"):
            raise ValueError('density phải là "pak" hoặc "knn".')
        k_max = self.k_max
        if self.density == "knn":
            if self.k is None:
                raise ValueError('Cần truyền k khi density="knn".')
            k_max = max(k_max, self.k)
        if self.intrinsic_dim is None:
            k_max = max(k_max, 2)  # TWO-NN cần hai láng giềng.
        k_max = min(k_max, len(X) - 1)
        neighbors = compute_neighbors(X, k_max, metric=self.metric)
        d = self.intrinsic_dim
        if d is None:
            d = twonn(neighbors.distances)

        if self.density == "knn":
            density = knn_density(X, self.k, intrinsic_dim=d, neighbors=neighbors)
        else:
            density = pak_density(
                X, intrinsic_dim=d, k_max=k_max, D_thr=self.D_thr, neighbors=neighbors
            )
        self.prelim_ = preliminary_clustering(density, X, metric=self.metric)
        self.density_ = density
        self.intrinsic_dim_ = density.intrinsic_dim
        return self.set_Z(self.Z)

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """``fit(X)`` rồi trả về ``labels_halo_`` (halo = −1)."""
        return self.fit(X).labels_halo_

    def set_Z(self, Z: float) -> "DPA":
        """Đổi Z và chỉ chạy lại bước gộp và halo, dùng cache ``density_`` và ``prelim_``.

        Args:
            Z: giá trị Z mới.

        Returns:
            self, với ``labels_``, ``labels_halo_``, ``topography_``... đã cập nhật.

        Raises:
            RuntimeError: gọi trước ``fit``.
        """
        if not hasattr(self, "prelim_"):
            raise RuntimeError("Cần gọi fit(X) trước set_Z.")
        self.result_ =merge_clusters(self.density_, self.prelim_, Z)
        self.Z = Z
        self.labels_ = self.result_.labels
        self.labels_halo_ = self.result_.labels_halo
        self.centers_ = self.result_.centers
        self.topography_ = self.result_.topography
        self.n_clusters_ = self.result_.n_clusters
        return self
