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
from numbers import Real

import numpy as np
from scipy.special import gammaln
from sklearn.neighbors import KDTree, NearestNeighbors
from sklearn.utils.validation import check_array

from .intrinsic_dimension import twonn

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
    """Tìm k_max láng giềng gần nhất của mọi điểm bằng scikit-learn.

    Args:
        X: dữ liệu (N, D).
        k_max: số nguyên trong [1, N − 1], không tính chính điểm đó.
        metric: độ đo khoảng cách, truyền thẳng cho ``sklearn.neighbors.NearestNeighbors``.

    Returns:
        NeighborGraph với distances và indices dạng (N, k_max).
    """
    algorithm = "kd_tree" if metric in KDTree.valid_metrics else "auto"
    model = NearestNeighbors(algorithm=algorithm, metric=metric).fit(X)
    k_max = _validate_neighbor_count(k_max, model.n_samples_fit_, "k_max")
    # Truy vấn tập fit để loại chính điểm theo chỉ số, kể cả khi có điểm trùng toạ độ.
    distances, indices = model.kneighbors(n_neighbors=k_max)
    if not np.all(np.isfinite(distances)):
        raise ValueError("Khoảng cách láng giềng có NaN hoặc vô hạn.")
    return NeighborGraph(distances=distances, indices=indices)


def _validate_neighbor_count(k: int, n_samples: int, name: str) -> int:
    if isinstance(k, (bool, np.bool_)) or not isinstance(k, (int, np.integer)):
        raise ValueError(f"{name} phải là số nguyên.")
    if not 1 <= k < n_samples:
        raise ValueError(f"{name} phải nằm trong [1, {n_samples - 1}], nhận {k}.")
    return int(k)


def _validate_neighbor_graph(neighbors: NeighborGraph, n_samples: int, min_neighbors: int) -> None:
    distances, indices = neighbors.distances, neighbors.indices
    if not (isinstance(distances, np.ndarray) and isinstance(indices, np.ndarray)):
        raise ValueError("neighbors.distances và neighbors.indices phải là mảng NumPy.")
    if distances.ndim != 2 or distances.shape != indices.shape or distances.shape[0] != n_samples:
        raise ValueError("neighbors.distances và neighbors.indices phải có cùng dạng (N, k_max).")
    if not min_neighbors <= neighbors.k_max < n_samples:
        raise ValueError(f"neighbors phải có ít nhất {min_neighbors} cột và ít hơn {n_samples} cột.")
    if distances.dtype.kind not in "fiu" or not np.all(np.isfinite(distances)):
        raise ValueError("neighbors.distances phải chứa số thực hữu hạn.")
    if np.any(distances[:, 0] < 0) or np.any(distances[:, 1:] < distances[:, :-1]):
        raise ValueError("neighbors.distances phải không âm và sắp tăng dần theo cột.")
    if indices.dtype.kind not in "iu" or np.any(indices < 0) or np.any(indices >= n_samples):
        raise ValueError("neighbors.indices phải chứa chỉ số nguyên trong [0, N − 1].")
    if np.any(indices == np.arange(n_samples)[:, None]):
        raise ValueError("neighbors.indices không được chứa chính điểm truy vấn.")
    sorted_indices = np.sort(indices, axis=1)
    if np.any(sorted_indices[:, 1:] == sorted_indices[:, :-1]):
        raise ValueError("neighbors.indices không được lặp chỉ số trong cùng một hàng.")


def _validate_intrinsic_dim(intrinsic_dim: float) -> float:
    message = "intrinsic_dim phải là số thực dương hữu hạn."
    if isinstance(intrinsic_dim, (bool, np.bool_)) or not isinstance(intrinsic_dim, Real):
        raise ValueError(message)
    try:
        intrinsic_dim = float(intrinsic_dim)
    except OverflowError as exc:
        raise ValueError(message) from exc
    if not np.isfinite(intrinsic_dim) or intrinsic_dim <= 0:
        raise ValueError(message)
    return intrinsic_dim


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

    Cực đại hoá likelihood ở công thức (1), mục 2.1.1 của bài. Tính trực tiếp trong
    không gian log với log(ω_d) = (d/2) log(π) − log Γ(d/2 + 1).
    Dùng cho ablation EXP03 (k = 5, 10, 20, 50).

    Args:
        X: dữ liệu hữu hạn (N, D).
        k: số láng giềng cố định, số nguyên trong [1, N − 1].
        intrinsic_dim: số thực dương hữu hạn d. Nếu None, ước lượng bằng ``twonn``.
        neighbors: đồ thị láng giềng tính trên cùng dữ liệu X, cùng thứ tự mẫu và theo độ đo
            khoảng cách muốn dùng. Cần ít nhất k cột (ít nhất 2 nếu chạy TWO-NN).
            Nếu None, tìm láng giềng theo khoảng cách Euclid.

    Returns:
        DensityResult với ``log_rho_err = 1/sqrt(k)``, ``k_hat = k`` cho mọi điểm, ``method="knn"``.

    Raises:
        ValueError: đầu vào không hợp lệ, TWO-NN không ước lượng được d, khoảng cách tới
            láng giềng thứ k bằng 0 hoặc log mật độ không hữu hạn. Các điểm trùng toạ độ
            vẫn được tính là láng giềng nếu bán kính thứ k dương ở mọi điểm.
    """
    X = check_array(X, dtype=np.float64)
    n_samples = X.shape[0]
    k = _validate_neighbor_count(k, n_samples, "k")

    min_neighbors = k
    if intrinsic_dim is None:
        if n_samples < 3:
            raise ValueError("Cần ít nhất 3 điểm để có hai láng giềng cho TWO-NN.")
        min_neighbors = max(k, 2)
    else:
        intrinsic_dim = _validate_intrinsic_dim(intrinsic_dim)
    if neighbors is None:
        neighbors = compute_neighbors(X, min_neighbors)
    else:
        _validate_neighbor_graph(neighbors, n_samples, min_neighbors)

    r_k = neighbors.distances[:, k - 1]
    if np.any(r_k == 0):
        raise ValueError("Khoảng cách tới láng giềng thứ k bằng 0, không thể ước lượng mật độ hữu hạn.")

    if intrinsic_dim is None:
        intrinsic_dim = _validate_intrinsic_dim(twonn(neighbors.distances))

    half_dim = intrinsic_dim / 2.0
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        log_unit_volume = half_dim * np.log(np.pi) - gammaln(half_dim + 1.0)
        log_rho = np.log(k) - log_unit_volume - intrinsic_dim * np.log(r_k, dtype=np.float64)
    if not np.all(np.isfinite(log_rho)):
        raise ValueError("log_rho có NaN hoặc vô hạn.")

    return DensityResult(
        log_rho=log_rho,
        log_rho_err=np.full(n_samples, 1.0 / np.sqrt(k)),
        k_hat=np.full(n_samples, k, dtype=int),
        neighbors=neighbors,
        intrinsic_dim=intrinsic_dim,
        method="knn",
    )
