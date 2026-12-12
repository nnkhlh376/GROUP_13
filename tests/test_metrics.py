"""Test cho src/metrics.py (issue #7)."""

import math

import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from src.metrics import (
    accuracy,
    ari,
    evaluate_dpa,
    halo_rates,
    nmi,
    nmi_dpa,
    nmi_halo,
    signed_deviation,
)

# 10 điểm: 3 nhiễu thật (−1), lớp 0 và lớp 1.
Y_TRUE = np.array([0, 0, 0, 1, 1, 1, 1, -1, -1, -1])


# ---------- ACC ----------

def test_accuracy_perfect_with_permuted_labels():
    y = np.array([0, 0, 1, 1, 2, 2])
    assert accuracy(y, np.array([5, 5, 3, 3, 9, 9])) == 1.0


def test_accuracy_hand_computed():
    y = np.array([0, 0, 0, 1, 1, 1])
    p = np.array([1, 1, 0, 0, 0, 0])
    # Ghép tốt nhất: cụm 1 → lớp 0 (2 điểm), cụm 0 → lớp 1 (3 điểm) → 5/6.
    assert accuracy(y, p) == pytest.approx(5 / 6)


def test_accuracy_extra_cluster_counts_as_wrong():
    y = np.array([0, 0, 0, 0])
    p = np.array([0, 0, 1, 1])
    assert accuracy(y, p) == 0.5


def test_accuracy_single_cluster_for_two_classes():
    y = np.array([0, 0, 0, 1])
    assert accuracy(y, np.zeros(4, dtype=int)) == 0.75


def test_accuracy_drops_true_noise_by_default():
    p = np.array([1, 1, 1, 0, 0, 0, 0, 7, 8, 9])
    assert accuracy(Y_TRUE, p) == 1.0
    assert accuracy(Y_TRUE, p, drop_true_noise=False) == pytest.approx(8 / 10)


def test_accuracy_predicted_noise():
    y = np.array([0, 0, 1, 1])
    p = np.array([0, -1, 1, 1])
    assert accuracy(y, p) == 0.75                         # −1 còn sót bị tính là sai
    assert accuracy(y, p, drop_pred_noise=True) == 1.0   # HDBSCAN: bỏ điểm noise
    assert accuracy(y, np.full(4, -1)) == 0.0


def test_accuracy_matches_brute_force():
    """So với thử mọi hoán vị trên dữ liệu nhỏ."""
    from itertools import permutations

    rng = np.random.default_rng(0)
    for _ in range(20):
        y = rng.integers(0, 3, size=30)
        p = rng.integers(0, 3, size=30)
        best = max(np.mean(np.array(perm)[p] == y) for perm in permutations(range(3)))
        assert accuracy(y, p) == pytest.approx(best)


# ---------- NMI, ARI ----------

def test_nmi_and_ari_match_sklearn_after_dropping_noise():
    rng = np.random.default_rng(1)
    y = rng.integers(-1, 3, size=200)
    p = rng.integers(0, 4, size=200)
    keep = y != -1
    assert nmi(y, p) == pytest.approx(normalized_mutual_info_score(y[keep], p[keep]))
    assert ari(y, p) == pytest.approx(adjusted_rand_score(y[keep], p[keep]))


def test_drop_pred_noise_for_hdbscan():
    y = np.array([0, 0, 1, 1, -1])
    p = np.array([0, -1, 1, 1, 0])
    keep = np.array([True, False, True, True, False])
    assert nmi(y, p, drop_pred_noise=True) == pytest.approx(
        normalized_mutual_info_score(y[keep], p[keep])
    )


def test_nmi_dpa_ignores_true_noise():
    labels = np.array([1, 1, 1, 0, 0, 0, 0, 0, 1, 0])  # nhiễu được gán lung tung
    assert nmi_dpa(Y_TRUE, labels) == pytest.approx(1.0)


def test_nmi_halo_treats_halo_and_noise_as_same_label():
    labels_halo = np.array([1, 1, 1, 0, 0, 0, 0, -1, -1, -1])
    assert nmi_halo(Y_TRUE, labels_halo) == pytest.approx(1.0)
    shifted = labels_halo.copy()
    shifted[0] = -1  # một điểm lớp 0 bị gán halo
    assert nmi_halo(Y_TRUE, shifted) == pytest.approx(normalized_mutual_info_score(Y_TRUE, shifted))
    assert nmi_halo(Y_TRUE, shifted) < 1.0


# ---------- FNR / FPR ----------

def test_halo_rates_hand_computed():
    # Nhiễu thật: chỉ số 7, 8, 9. Halo: 0, 7, 8.
    labels_halo = np.array([-1, 0, 0, 1, 1, 1, 1, -1, -1, 1])
    fnr, fpr = halo_rates(Y_TRUE, labels_halo)
    assert fnr == pytest.approx(1 / 3)   # điểm 9 là nhiễu nhưng không bị gán halo
    assert fpr == pytest.approx(1 / 7)   # điểm 0 không nhiễu nhưng bị gán halo


def test_halo_rates_without_noise_is_nan():
    fnr, fpr = halo_rates(np.array([0, 1, 1]), np.array([0, -1, 1]))
    assert math.isnan(fnr)
    assert fpr == pytest.approx(1 / 3)


# ---------- evaluate_dpa ----------

def test_evaluate_dpa_keys_and_values():
    labels = np.array([1, 1, 1, 0, 0, 0, 0, 0, 1, 0])
    labels_halo = np.array([1, 1, 1, 0, 0, 0, 0, -1, -1, -1])
    m = evaluate_dpa(Y_TRUE, labels, labels_halo)
    assert set(m) == {"n_clusters", "NMI_dpa", "NMI_halo", "FNR_halo", "FPR_halo", "ACC", "ARI"}
    assert m["n_clusters"] == 2
    assert m["NMI_dpa"] == m["NMI_halo"] == m["ACC"] == m["ARI"] == pytest.approx(1.0)
    assert m["FNR_halo"] == m["FPR_halo"] == 0.0


# ---------- Sai lệch ----------

@pytest.mark.parametrize(
    "ours, paper, expected",
    [
        (0.95, 1.0, (-5.0, "%")),
        (1.1, 1.0, (10.0, "%")),
        (-0.9, -1.0, (10.0, "%")),   # chia cho |gốc| nên dấu vẫn là (nhóm − gốc)
        (0.003, 0.0, (0.003, "abs")),
    ],
)
def test_signed_deviation(ours, paper, expected):
    value, unit = signed_deviation(ours, paper)
    assert unit == expected[1]
    assert value == pytest.approx(expected[0])


# ---------- Đầu vào sai ----------

@pytest.mark.parametrize(
    "fn", [nmi, ari, accuracy, nmi_dpa, nmi_halo, halo_rates]
)
def test_shape_mismatch_rejected(fn):
    with pytest.raises(ValueError):
        fn(np.array([0, 1, 2]), np.array([0, 1]))


def test_all_noise_rejected():
    with pytest.raises(ValueError, match="Không còn điểm"):
        nmi_dpa(np.full(5, -1), np.zeros(5, dtype=int))
