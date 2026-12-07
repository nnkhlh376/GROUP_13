"""Lớp DPA tích hợp toàn bộ pipeline.

Phụ trách: B.

BẢN NHÁP INTERFACE (issue #3), cần cả nhóm duyệt.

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

from .density import D_THR_DEFAULT


class DPA:
    """Density Peak Advanced (d'Errico et al., 2021).

    Args:
        Z: mức tin cậy thống kê của Heuristic 3; tham số tự do duy nhất của DPA.
        density: ``"pak"`` (DPA đầy đủ) hoặc ``"knn"`` (k cố định, cho ablation EXP03).
        k: số láng giềng khi ``density="knn"``; bỏ qua khi dùng PAk.
        k_max: số láng giềng tối đa của PAk.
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
        k_max: int = 100,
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
        raise NotImplementedError

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """``fit(X)`` rồi trả về ``labels_halo_`` (halo = −1)."""
        return self.fit(X).labels_halo_

    def set_Z(self, Z: float) -> "DPA":
        """Đổi Z và chỉ chạy lại bước gộp và halo, dùng cache ``density_`` và ``prelim_``.

        Args:
            Z: giá trị Z mới.

        Returns:
            self, với ``labels_``, ``labels_halo_``, ``topography_``... đã cập nhật.
        """
        raise NotImplementedError
