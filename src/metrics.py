"""NMI, ARI, ACC (Hungarian), NMI_dpa, NMI_halo, FNR_halo, FPR_halo, độ lệch tương đối.

Phụ trách: C.

Quy ước (xem README, mục "Quy ước độ đo"):

- Nhãn −1 ở ground truth là điểm nhiễu; nhãn −1 ở dự đoán là halo (DPA) hoặc noise (HDBSCAN).
- **NMI_dpa:** nhãn DPA không halo (mọi điểm đều được gán), bỏ các điểm có nhãn thật −1.
- **NMI_halo:** tính trên mọi điểm; halo và nhiễu thật đều mang nhãn −1, tức là cùng một nhãn.
- **FNR_halo / FPR_halo:** coi "halo" là dự đoán "nhiễu". FNR = tỉ lệ điểm nhiễu thật không bị gán
  halo; FPR = tỉ lệ điểm không nhiễu bị gán halo.
- **ACC, ARI, NMI cho baseline (Hình 6):** bỏ điểm có nhãn thật −1; với HDBSCAN bỏ thêm các điểm bị
  gán noise (``drop_pred_noise=True``).
- **ACC:** ghép cụm dự đoán với lớp thật bằng thuật toán Hungarian
  (``scipy.optimize.linear_sum_assignment``) sao cho số điểm khớp là lớn nhất. Điểm dự đoán −1 còn
  sót lại (khi ``drop_pred_noise=False``) bị tính là sai.
- **NMI** dùng ``sklearn.metrics.normalized_mutual_info_score`` với chuẩn hoá trung bình cộng
  (mặc định của sklearn). Bài không nói rõ cách chuẩn hoá; ghi vào phần sai lệch của báo cáo.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

NOISE = -1


def _as_labels(y_true, y_pred) -> tuple[np.ndarray, np.ndarray]:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.ndim != 1 or y_true.shape != y_pred.shape:
        raise ValueError(f"y_true và y_pred phải là mảng 1 chiều cùng độ dài, nhận {y_true.shape} và {y_pred.shape}.")
    if y_true.size == 0:
        raise ValueError("Mảng nhãn rỗng.")
    return y_true, y_pred


def _filter(y_true, y_pred, drop_true_noise: bool, drop_pred_noise: bool):
    y_true, y_pred = _as_labels(y_true, y_pred)
    keep = np.ones(y_true.size, dtype=bool)
    if drop_true_noise:
        keep &= y_true != NOISE
    if drop_pred_noise:
        keep &= y_pred != NOISE
    if not keep.any():
        raise ValueError("Không còn điểm nào sau khi bỏ nhiễu.")
    return y_true[keep], y_pred[keep]


def nmi(y_true, y_pred, drop_true_noise: bool = True, drop_pred_noise: bool = False) -> float:
    """NMI sau khi bỏ nhiễu theo quy ước baseline (mặc định: bỏ điểm có nhãn thật −1)."""
    t, p = _filter(y_true, y_pred, drop_true_noise, drop_pred_noise)
    return float(normalized_mutual_info_score(t, p))


def ari(y_true, y_pred, drop_true_noise: bool = True, drop_pred_noise: bool = False) -> float:
    """Adjusted Rand Index sau khi bỏ nhiễu theo quy ước baseline."""
    t, p = _filter(y_true, y_pred, drop_true_noise, drop_pred_noise)
    return float(adjusted_rand_score(t, p))


def accuracy(y_true, y_pred, drop_true_noise: bool = True, drop_pred_noise: bool = False) -> float:
    """ACC với ghép nhãn Hungarian.

    Mỗi cụm dự đoán ghép với nhiều nhất một lớp thật và ngược lại, chọn cách ghép có nhiều điểm khớp
    nhất. Cụm thừa (khi số cụm khác số lớp) không ghép được nên mọi điểm của nó bị tính là sai.
    Điểm dự đoán −1 không bao giờ được ghép.
    """
    t, p = _filter(y_true, y_pred, drop_true_noise, drop_pred_noise)
    classes, t_idx = np.unique(t, return_inverse=True)
    clusters = np.unique(p[p != NOISE])
    if clusters.size == 0:
        return 0.0
    in_cluster = p != NOISE
    p_idx = np.searchsorted(clusters, p[in_cluster])
    # contingency[c, k] = số điểm thuộc cụm dự đoán c và lớp thật k.
    contingency = np.zeros((clusters.size, classes.size), dtype=np.int64)
    np.add.at(contingency, (p_idx, t_idx[in_cluster]), 1)
    rows, cols = linear_sum_assignment(contingency, maximize=True)
    return float(contingency[rows, cols].sum() / t.size)


def nmi_dpa(y_true, labels) -> float:
    """NMI_dpa: nhãn DPA không halo, bỏ điểm có nhãn thật −1."""
    return nmi(y_true, labels, drop_true_noise=True, drop_pred_noise=False)


def nmi_halo(y_true, labels_halo) -> float:
    """NMI_halo: tính trên mọi điểm, halo (−1) và nhiễu thật (−1) là cùng một nhãn."""
    return nmi(y_true, labels_halo, drop_true_noise=False, drop_pred_noise=False)


def halo_rates(y_true, labels_halo) -> tuple[float, float]:
    """(FNR_halo, FPR_halo), coi halo là dự đoán nhiễu.

    FNR = FN / (TP + FN): tỉ lệ điểm nhiễu thật không bị gán halo.
    FPR = FP / (FP + TN): tỉ lệ điểm không nhiễu bị gán halo.
    Trả ``nan`` cho tỉ lệ có mẫu số bằng 0 (ví dụ dữ liệu không có nhiễu như Digits).
    """
    y_true, labels_halo = _as_labels(y_true, labels_halo)
    is_noise = y_true == NOISE
    is_halo = labels_halo == NOISE
    n_noise, n_clean = int(is_noise.sum()), int((~is_noise).sum())
    fnr = float(np.sum(is_noise & ~is_halo) / n_noise) if n_noise else float("nan")
    fpr = float(np.sum(~is_noise & is_halo) / n_clean) if n_clean else float("nan")
    return fnr, fpr


def evaluate_dpa(y_true, labels, labels_halo) -> dict[str, float]:
    """Mọi độ đo của Bảng 1 cộng ACC, ARI, gom thành dict để ghi W&B.

    Args:
        y_true: nhãn thật, −1 là nhiễu.
        labels: nhãn DPA không halo (``MergedClustering.labels``).
        labels_halo: nhãn DPA có halo = −1 (``MergedClustering.labels_halo``).
    """
    fnr, fpr = halo_rates(y_true, labels_halo)
    return {
        "n_clusters": int(np.unique(np.asarray(labels)[np.asarray(labels) != NOISE]).size),
        "NMI_dpa": nmi_dpa(y_true, labels),
        "NMI_halo": nmi_halo(y_true, labels_halo),
        "FNR_halo": fnr,
        "FPR_halo": fpr,
        "ACC": accuracy(y_true, labels),
        "ARI": ari(y_true, labels),
    }


def signed_deviation(ours: float, paper: float) -> tuple[float, str]:
    """Sai lệch giữ dấu so với bài: (nhóm − gốc) / |gốc| × 100%.

    Khi giá trị gốc bằng 0 thì không chia được, trả chênh lệch tuyệt đối (nhóm − gốc).

    Returns:
        (giá trị, đơn vị) với đơn vị là ``"%"`` hoặc ``"abs"``.
    """
    diff = float(ours) - float(paper)
    if paper == 0:
        return diff, "abs"
    return diff / abs(float(paper)) * 100.0, "%"
