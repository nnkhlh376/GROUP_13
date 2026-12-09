"""Ước lượng số chiều nội tại bằng TWO-NN (Facco et al., 2017; trích [12] trong bài).

Phụ trách: C (chuyển từ A, họp 07/12).

Ý tưởng: với mỗi điểm i, gọi r_{i,1}, r_{i,2} là khoảng cách tới láng giềng gần nhất và gần nhì.
Nếu mật độ gần như không đổi trong phạm vi láng giềng thứ hai thì μ_i = r_{i,2} / r_{i,1} tuân theo
phân phối Pareto f(μ) = d·μ^(−d−1) với μ ≥ 1, nên hàm phân phối tích luỹ F(μ) = 1 − μ^(−d) và

    −log(1 − F(μ)) = d · log μ.

Ước lượng d bằng hồi quy tuyến tính qua gốc toạ độ của y = −log(1 − F_emp(μ)) theo x = log μ,
với F_emp là hàm phân phối thực nghiệm. Bỏ một phần μ lớn nhất trước khi hồi quy, vì đuôi phân phối
nhạy với nhiễu và với giả thiết mật độ không đổi.
"""

from __future__ import annotations

import numpy as np


def twonn(distances: np.ndarray, discard_fraction: float = 0.1) -> float:
    """Ước lượng số chiều nội tại d bằng TWO-NN.

    Args:
        distances: mảng (N, ≥2), khoảng cách tới láng giềng thứ 1 và thứ 2 ở hai cột đầu
            (lấy từ ``NeighborGraph.distances``, không gồm chính điểm đó).
        discard_fraction: tỉ lệ μ lớn nhất bị bỏ, trong [0, 1).

    Returns:
        Số chiều nội tại d (số thực dương).

    Raises:
        ValueError: đầu vào sai dạng; có NaN/vô hạn/số âm; có hàng r_{i,2} < r_{i,1} (cột chưa
            sắp tăng dần); hoặc còn quá ít điểm hợp lệ để hồi quy.

    Ghi chú (cho mục "sai lệch so với bản gốc" của báo cáo):
        Hàm phân phối thực nghiệm dùng F_emp(μ_(i)) = i/N (μ sắp tăng dần, i = 1..N), theo Facco
        et al. 2017. Một số cài đặt dùng (i − 1)/N; hai cách lệch nhau cỡ 1/N, không đáng kể
        với N ≥ 1000.
    """
    distances = np.asarray(distances, dtype=np.float64)
    if distances.ndim != 2 or distances.shape[1] < 2:
        raise ValueError(f"distances phải có dạng (N, ≥2), nhận {distances.shape}.")
    if not 0.0 <= discard_fraction < 1.0:
        raise ValueError(f"discard_fraction phải nằm trong [0, 1), nhận {discard_fraction}.")

    r1, r2 = distances[:, 0], distances[:, 1]
    if not (np.all(np.isfinite(r1)) and np.all(np.isfinite(r2))):
        raise ValueError("distances có NaN hoặc vô hạn ở hai cột đầu.")
    if np.any(r1 < 0):
        raise ValueError("distances có giá trị âm.")
    if np.any(r2 < r1):
        raise ValueError(
            f"{int(np.sum(r2 < r1))} hàng có r2 < r1: cột láng giềng phải sắp theo khoảng cách tăng dần."
        )
    # Điểm trùng toạ độ (r1 = 0) làm μ vô hạn; bỏ chúng.
    valid = r1 > 0
    mu = np.sort(r2[valid] / r1[valid])

    n = mu.size
    n_keep = int(np.floor(n * (1.0 - discard_fraction)))
    if n_keep < 2:
        raise ValueError(f"Chỉ còn {n_keep} điểm hợp lệ sau khi lọc, không đủ để ước lượng.")

    # F_emp(μ_(i)) = i / N với i = 1..N (μ đã sắp tăng dần). Giữ n_keep giá trị nhỏ nhất,
    # nên i/N < 1 và log(1 − F) luôn hữu hạn khi discard_fraction > 0. Khi discard_fraction = 0
    # thì bỏ điểm cuối (F = 1).
    n_keep = min(n_keep, n - 1)
    F = np.arange(1, n_keep + 1) / n
    x = np.log(mu[:n_keep])
    y = -np.log1p(-F)

    # Hồi quy qua gốc toạ độ: d = Σ x·y / Σ x².
    denom = np.dot(x, x)
    if denom == 0.0:
        raise ValueError("Mọi μ đều bằng 1 (r1 = r2), không ước lượng được d.")
    return float(np.dot(x, y) / denom)
