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
from scipy.special import gammaln, logsumexp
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
    return _validate_positive_real(intrinsic_dim, "intrinsic_dim")


def _validate_positive_real(value: float, name: str) -> float:
    message = f"{name} phải là số thực dương hữu hạn."
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
        raise ValueError(message)
    try:
        value = float(value)
    except OverflowError as exc:
        raise ValueError(message) from exc
    if not np.isfinite(value) or value <= 0:
        raise ValueError(message)
    return value


_LOG2 = np.log(2.0)
_EPS = np.finfo(np.float64).eps


def _log_unit_ball_volume(d: float) -> float:
    half_dim = d / 2.0
    return half_dim * np.log(np.pi) - gammaln(half_dim + 1.0)


def _log_radius_ratio(hi: np.ndarray, lo: np.ndarray) -> np.ndarray:
    """Compute log(hi / lo) for positive ordered radii."""
    # Preserve the input precision for the gap before evaluating its logarithm.
    near = hi * 0.5 <= lo
    result = np.empty_like(hi, dtype=np.float64)
    dtype = np.result_type(hi, np.float64)
    result[near] = np.log1p(np.divide(hi[near] - lo[near], lo[near], dtype=dtype))
    result[~near] = np.log(hi[~near], dtype=dtype) - np.log(lo[~near], dtype=dtype)
    return result


def _log1mexp(x: np.ndarray) -> np.ndarray:
    """Compute log(1 - exp(-x)) for nonnegative x, including exact zero."""
    result = np.empty_like(x)
    small = x <= _LOG2
    with np.errstate(divide="ignore", under="ignore"):
        result[small] = np.log(-np.expm1(-x[small]))
        result[~small] = np.log1p(-np.exp(-x[~small]))
    return result


def _logcosh(x: np.ndarray) -> np.ndarray:
    x = np.abs(x)
    result = np.empty_like(x)
    small = x <= 1.0
    with np.errstate(over="ignore", under="ignore"):
        result[small] = np.log1p(2.0 * np.sinh(x[small] / 2.0) ** 2)
        result[~small] = x[~small] - _LOG2 + np.log1p(np.exp(-2.0 * x[~small]))
    return result


def _lrt_statistic(ri: np.ndarray, rj: np.ndarray, k: int, d: float) -> np.ndarray:
    """Compare the two radii of rank k - 1 as in Eqs. (11)–(12)."""
    ratio = _log_radius_ratio(np.maximum(ri, rj), np.minimum(ri, rj))
    with np.errstate(over="ignore", under="ignore"):
        # An out-of-range positive statistic still rejects at any finite threshold.
        return 4.0 * (k - 1) * _logcosh(d * (ratio / 2.0))


def _select_k_hat(distances: np.ndarray, indices: np.ndarray, d: float, D_thr: float) -> np.ndarray:
    """Test ranks 4 through K, using K for points with no rejection."""
    n, K = distances.shape
    k_hat = np.full(n, K, dtype=int)
    active = np.arange(n)
    for k in range(4, K + 1):
        if not active.size:
            break
        j = indices[active, k - 1]
        statistic = _lrt_statistic(distances[active, k - 2], distances[j, k - 2], k, d)
        reject = statistic >= D_thr
        k_hat[active[reject]] = k - 1
        active = active[~reject]
    return k_hat


def _log_shell_volumes(radii: np.ndarray, d: float, log_omega: float) -> np.ndarray:
    """Compute log shell volumes for a single prefix of positive radii."""
    gap = _log_radius_ratio(radii[1:], radii[:-1])
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        log_shells = log_omega + d * np.log(radii, dtype=np.result_type(radii, np.float64))
        x = d * gap
        correction = _log1mexp(x)
        # A positive gap remains a positive shell even if d * gap is subnormal.
        tiny = (gap > 0) & (x < np.finfo(np.float64).tiny)
        correction[tiny] = np.log(d) + np.log(gap[tiny])
        log_shells[1:] += correction
    # Check representability before allowing -inf to stand for exact zero.
    nonempty = np.r_[True, radii[1:] > radii[:-1]]
    log_shells = np.asarray(log_shells, dtype=np.float64)
    if not np.all(np.isfinite(log_shells[nonempty])):
        raise RuntimeError("log_shell_volumes có NaN hoặc vô hạn tại vỏ cầu dương.")
    log_shells[~nonempty] = -np.inf
    return log_shells


@dataclass(frozen=True)
class _PAkFit:
    log_rho: float
    a: float
    n_iter: int
    h: float
    tau: float
    err_bound: float
    grad_resid: float


def _scaled_pak_gradient(
    log_rho: float, shift: float, log_weights: np.ndarray, ranks: np.ndarray, k: int
) -> np.ndarray:
    mean_rank = (k + 1) / 2.0
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        rates = np.exp((log_rho + shift) + log_weights) / k
        return np.array([rates.sum() - 1.0, 1.0 - np.dot(ranks, rates) / mean_rank])


def _fit_pak_point(
    log_v: np.ndarray, *, point: int | None = None, tol_h: float = 1e-13, max_iter: int = 100
) -> _PAkFit:
    """Profile out F and solve the strictly increasing split score."""
    k = len(log_v)
    center = (k + 1) / 2.0
    nonempty = np.isfinite(log_v)
    if np.any(~nonempty & ~np.isneginf(log_v)):
        raise RuntimeError(f"Log shell volumes non-finite at point {point}, k_hat={k}.")
    ranks = np.flatnonzero(nonempty) + 1.0
    positive = ranks > center
    negative = ranks < center
    if not positive.any() or not negative.any():
        raise ValueError("No finite PAk MLE: nonempty shells must straddle the center rank.")

    shift = np.max(log_v[nonempty])
    with np.errstate(over="ignore"):
        shifted = log_v[nonempty] - shift
    upper, lower = ranks[positive], ranks[negative]
    above = shifted[positive] + np.log(upper - center)
    below = shifted[negative] + np.log(center - lower)
    s_min = upper[0] - lower[-1]
    s_max = upper[-1] - lower[0]
    lo = hi = 0.0
    h = tau = np.nan

    def fail(reason: str) -> None:
        raise RuntimeError(
            f"PAk {reason} at point {point}, k_hat={k}, |h|={abs(h)}, tau={tau}, "
            f"bracket=({lo}, {hi}), smin={s_min}, smax={s_max}."
        )

    def score(a: float) -> tuple[float, float, float]:
        with np.errstate(over="ignore", invalid="ignore"):
            z_plus = above + a * upper
            z_minus = below + a * lower
            p, n = logsumexp(z_plus), logsumexp(z_minus)
        if not (np.isfinite(p) and np.isfinite(n)):
            fail("non-finite P/N")
        derivative = np.dot(upper, np.exp(z_plus - p)) - np.dot(lower, np.exp(z_minus - n))
        with np.errstate(over="ignore"):
            return p - n, derivative, tol_h + 16 * _EPS * (abs(p) + abs(n) + 1)

    def finalize(a: float, n_iter: int) -> _PAkFit:
        nonlocal h, tau
        h, _, tau = score(a)
        if not (np.isfinite(h) and np.isfinite(tau) and abs(h) <= tau):
            fail("residual")
        log_weights = shifted + a * ranks
        log_rho = np.log(k) - (shift + logsumexp(log_weights))
        if not (np.isfinite(log_rho) and np.isfinite(a)):
            fail("non-finite result")
        err_bound = ranks[-1] / s_min * (abs(h) + tau)
        if not np.isfinite(err_bound):
            fail("non-finite error estimate")
        gradient = _scaled_pak_gradient(log_rho, shift, log_weights, ranks, k)
        if not np.all(np.isfinite(gradient)) or np.any(np.abs(gradient) > 1e-8):
            fail("gradient inconsistency")
        return _PAkFit(log_rho, a, n_iter, h, tau, err_bound, np.max(np.abs(gradient)))

    h, _, tau = score(0.0)
    if abs(h) <= tau:
        return finalize(0.0, 0)

    start_positive = h > 0
    lo, hi = sorted((-h / s_min, -h / s_max))
    lo -= 1e-9 * (1.0 + abs(lo))
    hi += 1e-9 * (1.0 + abs(hi))
    h_lo, _, tau_lo = score(lo)
    if abs(h_lo) <= tau_lo:
        return finalize(lo, 0)
    h_hi, _, tau_hi = score(hi)
    if abs(h_hi) <= tau_hi:
        return finalize(hi, 0)
    if not h_lo < 0 < h_hi:
        fail("invalid bracket")

    a = hi if start_positive else lo
    for iteration in range(1, max_iter + 1):
        h, derivative, tau = score(a)
        if abs(h) <= tau:
            return finalize(a, iteration)
        if h > 0:
            hi = a
        else:
            lo = a
        candidate = np.nan
        if np.isfinite(derivative) and derivative >= s_min * (1 - 1e-12):
            candidate = a - h / derivative
        if not lo < candidate < hi:
            candidate = lo / 2.0 + hi / 2.0
        if hi - lo <= 4 * _EPS * max(1.0, abs(a)):
            h, _, tau = score(candidate)
            if abs(h) <= tau:
                return finalize(candidate, iteration)
            fail("collapsed bracket")
        a = candidate
    fail("iteration budget exhausted")


def pak_density(
    X: np.ndarray,
    intrinsic_dim: float | None = None,
    k_max: int = 1000,
    D_thr: float = D_THR_DEFAULT,
    neighbors: NeighborGraph | None = None,
) -> DensityResult:
    """Ước lượng mật độ PAk (mục 2.1.1, SI Text S1).

    Với mỗi điểm i: chọn k̂_i bằng kiểm định likelihood ratio (công thức (2)), sau đó cực đại
    log-likelihood (S1) bằng Newton có bảo vệ trên score của profile likelihood, rồi tính
    ε_i = sqrt((4k̂_i + 2) / ((k̂_i − 1) k̂_i)).

    Args:
        X: dữ liệu (N, D).
        intrinsic_dim: số chiều nội tại d; nếu None thì ước lượng bằng ``twonn``.
        k_max: số nguyên trong [4, N − 1], mặc định 1000. Với 5 ≤ N ≤ 1000,
            truyền k_max=min(1000, N − 1) tường minh. Các thực nghiệm truyền K = 1000 tường minh.
        D_thr: ngưỡng kiểm định dương hữu hạn. Bác bỏ khi D_k >= D_thr.
        neighbors: đồ thị Euclid trên cùng X và cùng thứ tự mẫu, có ít nhất k_max cột.
            Nếu None thì tự tính. Đồ thị truyền vào được trả về nguyên vẹn.

    Returns:
        DensityResult với mật độ điểm chưa chuẩn hoá và ``method="pak"``.

    Raises:
        ValueError: đầu vào sai, điểm trùng tọa độ, hoặc nghiệm cực đại không hữu hạn.
        RuntimeError: kết quả không hữu hạn hoặc bộ giải không hội tụ.
    """
    return _pak_density(X, intrinsic_dim, k_max, D_thr, neighbors)


def _pak_density(
    X: np.ndarray,
    intrinsic_dim: float | None,
    k_max: int,
    D_thr: float,
    neighbors: NeighborGraph | None,
    *,
    diagnostics: list[_PAkFit] | None = None,
) -> DensityResult:
    """Shared estimator, with optional per-point diagnostics for validation."""
    X = check_array(X, dtype=np.float64)
    n_samples = X.shape[0]
    try:
        k_max = _validate_neighbor_count(k_max, n_samples, "k_max")
    except ValueError as exc:
        raise ValueError(
            f"{exc} PAk yêu cầu 4 <= k_max < N (N={n_samples}); "
            "truyền k_max=min(1000, N - 1) tường minh khi N >= 5."
        ) from exc
    if k_max < 4:
        raise ValueError("k_max phải có ít nhất 4 láng giềng để kiểm định likelihood ratio.")
    D_thr = _validate_positive_real(D_thr, "D_thr")
    if intrinsic_dim is not None:
        intrinsic_dim = _validate_intrinsic_dim(intrinsic_dim)
    if neighbors is None:
        neighbors = compute_neighbors(X, k_max)
    else:
        if not isinstance(neighbors, NeighborGraph):
            raise ValueError("neighbors phải là NeighborGraph.")
        _validate_neighbor_graph(neighbors, n_samples, k_max)

    distances = neighbors.distances[:, :k_max]
    indices = neighbors.indices[:, :k_max]
    duplicates = np.count_nonzero(distances[:, 0] == 0)
    if duplicates:
        raise ValueError(f"PAk requires distinct points: {duplicates} points have duplicates. De-duplicate X.")
    if intrinsic_dim is None:
        intrinsic_dim = _validate_intrinsic_dim(twonn(neighbors.distances))

    log_omega = _log_unit_ball_volume(intrinsic_dim)
    k_hat = _select_k_hat(distances, indices, intrinsic_dim, D_thr)
    # An outer shell is positive iff the outermost radius exceeds the radius
    # at floor((k + 1)/2). Count affected rows before fitting any of them.
    rows = np.arange(n_samples)
    no_mle = np.flatnonzero(distances[rows, k_hat - 1] == distances[rows, (k_hat + 1) // 2 - 1])
    if no_mle.size:
        raise ValueError(
            f"No finite PAk MLE for {no_mle.size} points (first index {no_mle[0]}): tied outer neighbours."
        )

    log_rho = np.empty(n_samples, dtype=np.float64)
    for i, k in enumerate(k_hat):
        try:
            log_v = _log_shell_volumes(distances[i, :k], intrinsic_dim, log_omega)
        except RuntimeError as exc:
            raise RuntimeError(f"PAk point {i}, k_hat={k}: {exc}") from exc
        fit = _fit_pak_point(log_v, point=i)
        log_rho[i] = fit.log_rho
        if diagnostics is not None:
            diagnostics.append(fit)
    k_float = k_hat.astype(np.float64)
    log_rho_err = np.sqrt((4 * k_float + 2) / ((k_float - 1) * k_float))
    for name, values in (("log_rho", log_rho), ("log_rho_err", log_rho_err)):
        if not np.all(np.isfinite(values)):
            raise RuntimeError(f"PAk {name} có NaN hoặc vô hạn.")
    return DensityResult(log_rho, log_rho_err, k_hat, neighbors, intrinsic_dim, "pak")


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

    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        log_unit_volume = _log_unit_ball_volume(intrinsic_dim)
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
