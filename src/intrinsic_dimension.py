"""Ước lượng số chiều nội tại bằng TWO-NN (Facco et al., 2017; trích [12] trong bài).

Phụ trách: C (chuyển từ A, họp 07/12).

BẢN NHÁP INTERFACE (issue #3), cần cả nhóm duyệt.
"""

from __future__ import annotations

import numpy as np


def twonn(distances: np.ndarray, discard_fraction: float = 0.1) -> float:
    """Ước lượng số chiều nội tại d bằng TWO-NN.

    μ_i = r_{i,2} / r_{i,1} tuân theo phân phối Pareto với F(μ) = 1 − μ^(−d), nên
    −log(1 − F(μ)) = d·log μ. Ước lượng d bằng hồi quy tuyến tính qua gốc toạ độ,
    sau khi bỏ ``discard_fraction`` các giá trị μ lớn nhất.

    Args:
        distances: mảng (N, ≥2), khoảng cách tới láng giềng thứ 1 và thứ 2 ở hai cột đầu
            (lấy từ ``NeighborGraph.distances``).
        discard_fraction: tỉ lệ μ lớn nhất bị bỏ để giảm ảnh hưởng của nhiễu.

    Returns:
        Số chiều nội tại d (số thực dương).
    """
    raise NotImplementedError
