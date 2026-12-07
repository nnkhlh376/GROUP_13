"""Ước lượng mật độ: PAk (mục 2.1.1 của bài) và mật độ kNN với k cố định (cho ablation EXP03).

Phụ trách: A.

BẢN NHÁP INTERFACE (issue #3), cần cả nhóm duyệt. Ký hiệu: xem ``report/notation.md``.

Luồng dữ liệu::

    X ──compute_neighbors──► NeighborGraph ──twonn──► d
                                   │                   │
                                   └──pak_density / knn_density──► DensityResult ──► clustering.py

Quy ước chung:
- Láng giềng **không** gồm chính điểm đó: cột 0 là láng giềng gần nhất (l = 1 trong bài).
- Mọi mảng theo điểm có độ dài N và cùng thứ tự với X.
- Log là log tự nhiên.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

D_THR_DEFAULT = 23.928
"""Ngưỡng kiểm định likelihood ratio của PAk, ứng với p-value 1e-6 (công thức (2))."""


@dataclass(frozen=True)
class NeighborGraph:
    """Danh sách k_max láng giềng gần nhất của mọi điểm, tính một lần và dùng chung.

    Attributes:
        distances: mảng (N, k_max), ``distances[i, l-1]`` = r_{i,l}, tăng dần theo cột.
        indices: mảng (N, k_max) kiểu int, ``indices[i, l-1]`` = chỉ số láng giềng thứ l của i.
    """

    distances: np.ndarray
    indices: np.ndarray

    @property
    def k_max(self) -> int:
        """Số láng giềng đã lưu cho mỗi điểm."""
        return self.indices.shape[1]


@dataclass(frozen=True)
class DensityResult:
    """Kết quả ước lượng mật độ, là đầu vào duy nhất của ``clustering.py``.

    Attributes:
        log_rho: mảng (N,), log ρ_i.
        log_rho_err: mảng (N,), ε_i, độ lệch chuẩn của log ρ_i.
        k_hat: mảng (N,) kiểu int, k̂_i, số láng giềng dùng để ước lượng mật độ tại i.
            Lân cận tối ưu NN_i = ``neighbors.indices[i, :k_hat[i]]``.
        neighbors: đồ thị láng giềng đã dùng; clustering dùng lại để khỏi tính lại kNN.
        intrinsic_dim: số chiều nội tại d đã dùng để tính thể tích.
        method: ``"pak"`` hoặc ``"knn"``, để ghi log W&B và phân biệt trong ablation.
    """

    log_rho: np.ndarray
    log_rho_err: np.ndarray
    k_hat: np.ndarray
    neighbors: NeighborGraph
    intrinsic_dim: float
    method: str


def compute_neighbors(X: np.ndarray, k_max: int, metric: str = "euclidean") -> NeighborGraph:
    """Tìm k_max láng giềng gần nhất của mọi điểm (KD-tree/ball tree của scikit-learn).

    Args:
        X: dữ liệu (N, D).
        k_max: số láng giềng cần lưu, không tính chính điểm đó.
        metric: độ đo khoảng cách, truyền thẳng cho ``sklearn.neighbors.NearestNeighbors``.

    Returns:
        NeighborGraph với distances và indices dạng (N, k_max).
    """
    raise NotImplementedError


def pak_density(
    X: np.ndarray,
    intrinsic_dim: float | None = None,
    k_max: int = 100,
    D_thr: float = D_THR_DEFAULT,
    neighbors: NeighborGraph | None = None,
) -> DensityResult:
    """Ước lượng mật độ PAk (mục 2.1.1, SI Text S1).

    Với mỗi điểm i: chọn k̂_i bằng kiểm định likelihood ratio (công thức (2)), sau đó cực đại
    log-likelihood (S1) theo (F_i, a) bằng Newton–Raphson và tính
    ε_i = sqrt((4k̂_i + 2) / ((k̂_i − 1) k̂_i)).

    Args:
        X: dữ liệu (N, D).
        intrinsic_dim: số chiều nội tại d; nếu None thì ước lượng bằng ``twonn``.
        k_max: số láng giềng tối đa được xét. Giá trị mặc định chỉ để thử, cần chốt sau benchmark #4.
        D_thr: ngưỡng kiểm định.
        neighbors: đồ thị láng giềng có sẵn, có ít nhất k_max cột; nếu None thì tự tính.

    Returns:
        DensityResult với ``method="pak"``.
    """
    raise NotImplementedError


def knn_density(
    X: np.ndarray,
    k: int,
    intrinsic_dim: float | None = None,
    neighbors: NeighborGraph | None = None,
) -> DensityResult:
    """Mật độ kNN với k cố định: ρ_i = k / (ω_d r_{i,k}^d).

    Dùng làm bản giả lập để B phát triển trước khi có PAk, và làm phương án so sánh
    trong ablation EXP03 (k = 5, 10, 20, 50). Không phải DPA hoàn chỉnh.

    Args:
        X: dữ liệu (N, D).
        k: số láng giềng cố định.
        intrinsic_dim: số chiều nội tại d; nếu None thì ước lượng bằng ``twonn``.
        neighbors: đồ thị láng giềng có sẵn, có ít nhất k cột.

    Returns:
        DensityResult với ``log_rho_err = 1/sqrt(k)``, ``k_hat = k`` cho mọi điểm, ``method="knn"``.
    """
    raise NotImplementedError
