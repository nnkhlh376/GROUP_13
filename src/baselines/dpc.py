"""DPC gốc (Rodriguez & Laio, Science 2014), dùng làm baseline cho Hình 6.

Phụ trách: C.

Theo mục 3.4 của bài DPA:

- Mật độ ước lượng bằng **kernel hàm mũ** có độ rộng d_c: ρ_i = Σ_{j≠i} exp(−d_ij / d_c).
  (Bài DPC 2014 dùng kernel Gaussian exp(−(d_ij/d_c)²); chọn bằng ``kernel="gaussian"``.)
- d_c chọn sao cho trung bình mỗi điểm có 2% tổng số điểm nằm trong bán kính d_c.
- δ_i = khoảng cách tới điểm gần nhất có mật độ lớn hơn; điểm có mật độ lớn nhất nhận
  δ = khoảng cách xa nhất từ nó.
- Tâm cụm là các điểm có γ = ρ·δ lớn nhất; số cụm do người dùng chọn. Điểm còn lại nhận nhãn của
  láng giềng mật độ cao hơn gần nhất, xét theo mật độ giảm dần.

Không tạo ma trận N×N (11 GB với SPIR2, xem ``report/benchmark.md``): mọi bước tính khoảng cách
đều làm theo khối ``block_size`` dòng.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist


class DPC:
    """Density Peak Clustering.

    Phần tốn thời gian (ρ, δ) không phụ thuộc số cụm, nên tính một lần trong ``fit``; sau đó
    ``labels_for(n)`` cho nhãn với n cụm bất kỳ gần như tức thì (dùng để vẽ NMI theo số cụm, Hình 6).

    Args:
        n_clusters: số cụm cho ``labels_`` sau khi fit.
        neighbor_fraction: tỉ lệ số láng giềng trung bình trong bán kính d_c (bài: 0,02).
        kernel: ``"exponential"`` (bài DPA) hoặc ``"gaussian"`` (bài DPC 2014).
        block_size: số dòng mỗi khối khi tính khoảng cách; khối 1000 dòng với N = 38.358 tốn
            khoảng 0,9 GB RAM đỉnh.
        n_dc_samples: số điểm lấy mẫu để ước lượng d_c; nếu N nhỏ hơn thì dùng toàn bộ (chính xác).
        random_state: seed cho việc lấy mẫu ước lượng d_c.

    Attributes:
        dc_: độ rộng kernel.
        rho_: mảng (N,) mật độ.
        delta_: mảng (N,) δ.
        nearest_higher_: mảng (N,) chỉ số điểm mật độ cao hơn gần nhất; −1 với điểm mật độ lớn nhất.
        gamma_: mảng (N,) γ = ρ·δ.
        centers_: chỉ số các tâm của ``labels_``.
        labels_: mảng (N,) nhãn 0..n_clusters−1.
    """

    def __init__(
        self,
        n_clusters: int = 2,
        neighbor_fraction: float = 0.02,
        kernel: str = "exponential",
        block_size: int = 1000,
        n_dc_samples: int = 2000,
        random_state: int | None = 0,
    ):
        if kernel not in ("exponential", "gaussian"):
            raise ValueError(f"kernel phải là 'exponential' hoặc 'gaussian', nhận {kernel!r}.")
        if not 0.0 < neighbor_fraction < 1.0:
            raise ValueError(f"neighbor_fraction phải nằm trong (0, 1), nhận {neighbor_fraction}.")
        self.n_clusters = n_clusters
        self.neighbor_fraction = neighbor_fraction
        self.kernel = kernel
        self.block_size = block_size
        self.n_dc_samples = n_dc_samples
        self.random_state = random_state

    # ---------- các bước tính ----------

    def _blocks(self, n):
        for start in range(0, n, self.block_size):
            yield start, min(start + self.block_size, n)

    def _estimate_dc(self, X: np.ndarray) -> float:
        """d_c = phân vị ``neighbor_fraction`` của khoảng cách giữa các cặp điểm khác nhau.

        Khi đó trung bình mỗi điểm có ``neighbor_fraction``·(N − 1) điểm khác trong bán kính d_c.
        Với N > ``n_dc_samples`` chỉ dùng khoảng cách từ một mẫu ngẫu nhiên các điểm tới mọi điểm.
        """
        n = X.shape[0]
        if n <= self.n_dc_samples:
            rows = np.arange(n)
        else:
            rows = np.random.default_rng(self.random_state).choice(n, self.n_dc_samples, replace=False)
        D = cdist(X[rows], X)
        D[np.arange(rows.size), rows] = np.nan  # bỏ khoảng cách tới chính nó
        return float(np.nanquantile(D, self.neighbor_fraction))

    def _density(self, X: np.ndarray, dc: float) -> np.ndarray:
        n = X.shape[0]
        rho = np.empty(n)
        for start, stop in self._blocks(n):
            D = cdist(X[start:stop], X) / dc
            K = np.exp(-D) if self.kernel == "exponential" else np.exp(-(D**2))
            rho[start:stop] = K.sum(axis=1) - 1.0  # trừ đóng góp exp(0) = 1 của chính điểm đó
        return rho

    def _delta(self, X: np.ndarray, rho: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = X.shape[0]
        # Thứ hạng theo mật độ giảm dần; mật độ bằng nhau thì chỉ số nhỏ hơn xếp trước, để mọi
        # điểm trừ điểm đầu tiên đều có ít nhất một điểm "cao hơn".
        order = np.argsort(-rho, kind="stable")
        rank = np.empty(n, dtype=np.int64)
        rank[order] = np.arange(n)

        delta = np.empty(n)
        nearest = np.full(n, -1, dtype=np.int64)
        for start, stop in self._blocks(n):
            D = cdist(X[start:stop], X)
            D[rank[None, :] >= rank[start:stop, None]] = np.inf
            nearest[start:stop] = np.argmin(D, axis=1)
            delta[start:stop] = D[np.arange(stop - start), nearest[start:stop]]
        top = order[0]
        nearest[top] = -1
        delta[top] = cdist(X[top : top + 1], X).max()
        return delta, nearest

    # ---------- API ----------

    def fit(self, X: np.ndarray) -> "DPC":
        """Tính d_c, ρ, δ, γ rồi gán nhãn với ``n_clusters`` cụm.

        Args:
            X: mảng (N, D) toạ độ các điểm, N ≥ 2.

        Returns:
            Chính đối tượng này, đã có ``dc_``, ``rho_``, ``delta_``, ``nearest_higher_``,
            ``gamma_``, ``centers_`` và ``labels_``.

        Raises:
            ValueError: nếu X không có dạng (N, D) với N ≥ 2, hoặc d_c = 0 do quá nhiều điểm
                trùng toạ độ.
        """
        X =np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[0] < 2:
            raise ValueError(f"X phải có dạng (N, D) với N ≥ 2, nhận {X.shape}.")
        self.dc_ = self._estimate_dc(X)
        if self.dc_ <= 0:
            raise ValueError("d_c = 0 (quá nhiều điểm trùng toạ độ), không ước lượng được mật độ.")
        self.rho_ = self._density(X, self.dc_)
        self.delta_, self.nearest_higher_ = self._delta(X, self.rho_)
        self.gamma_ = self.rho_ * self.delta_
        self._order = np.argsort(-self.rho_, kind="stable")
        self.labels_, self.centers_ = self._assign(self.n_clusters)
        return self

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        """Gọi ``fit(X)`` và trả về nhãn.

        Args:
            X: mảng (N, D) toạ độ các điểm, N ≥ 2.

        Returns:
            Mảng (N,) nhãn 0..n_clusters−1, giống ``labels_``.
        """
        return self.fit(X).labels_

    def labels_for(self, n_clusters: int) -> np.ndarray:
        """Nhãn với ``n_clusters`` tâm có γ lớn nhất, dùng lại ρ, δ đã tính trong ``fit``.

        Điểm mật độ lớn nhất luôn là tâm (nó không có điểm cao hơn để nhận nhãn); nếu nó không nằm
        trong top γ thì thay cho tâm có γ nhỏ nhất. Thực tế điều này gần như không xảy ra vì δ của
        nó là lớn nhất.
        """
        return self._assign(n_clusters)[0]

    def _assign(self, n_clusters: int) -> tuple[np.ndarray, np.ndarray]:
        n = self.rho_.size
        if not 1 <= n_clusters <= n:
            raise ValueError(f"n_clusters phải nằm trong [1, {n}], nhận {n_clusters}.")
        centers = np.argsort(-self.gamma_, kind="stable")[:n_clusters]
        top = self._order[0]
        if top not in centers:
            centers[-1] = top
        labels = np.full(n, -1, dtype=np.int64)
        labels[centers] = np.arange(n_clusters)
        for i in self._order:  # mật độ giảm dần: cha luôn được gán trước con
            if labels[i] < 0:
                labels[i] = labels[self.nearest_higher_[i]]
        return labels, centers
