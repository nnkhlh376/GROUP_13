"""So sánh hai cách đọc Heuristic 2 (điểm biên), tái lập bảng tab:border-rule ở mục 04c.

- ``cap``: quy tắc của nhóm, theo văn bản và Algorithm 2 của bài (``src.clustering.find_border_points``).
  Với mỗi cụm khác c' có mặt trong NN_i, xét điểm gần i nhất của c'; một điểm có thể là biên với
  nhiều cụm.
- ``mot_ung_vien``: chỉ xét láng giềng đầu tiên của i không thuộc cụm của i, nên mỗi điểm là biên
  với nhiều nhất một cụm. Đây là cách DADApy làm; hàm dưới đây được viết lại từ mô tả đó, không
  chép mã của DADApy.

Script không sửa ``src/``: hàm điểm biên chỉ được thay trong bộ nhớ khi chạy
(``src.clustering.find_border_points``), rồi trả lại như cũ. Mọi bước khác (PAk, k_max = 1000,
Heuristic 1, 3, lưới Z, cách chọn [Z_best]) giống notebook 01.

Chạy từ thư mục gốc của repo::

    python scripts/border_rule_check.py                 # cả năm bộ, khoảng 5 phút
    python scripts/border_rule_check.py SPIR2 SPIR3     # chỉ một số bộ

Kết quả in ra màn hình và ghi vào ``results/border_rule.csv``.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import src.clustering as C
from src.data import load_dataset
from src.metrics import evaluate_dpa
from src.model import DPA

DATASETS = ["CLUS8", "SPIR2", "AGGR", "SPIR3", "HORSE"]
Z_GRID = np.round(np.arange(0.5, 4.01, 0.1), 1)


def border_single_candidate(density, labels):
    """Điểm biên theo quy tắc một ứng viên. Trả về mảng (M, 2) các cặp (i, c') như find_border_points."""
    rows = density.neighbors.indices
    k_hat = density.k_hat
    found = []
    for i in range(len(labels)):
        own = labels[i]
        nn_i = rows[i, : k_hat[i]]
        foreign = nn_i[labels[nn_i] != own]
        if not len(foreign):
            continue
        j = foreign[0]
        nn_j = rows[j, : k_hat[j]]
        back = nn_j[labels[nn_j] == own]
        if len(back) and back[0] == i:
            found.append((i, labels[j]))
    return np.asarray(found, dtype=int).reshape(-1, 2)


RULES = {"cap": C.find_border_points, "mot_ung_vien": border_single_candidate}


def sweep(model, y):
    """Quét Z, chọn [Z_best] theo NMI_halo làm tròn 3 chữ số, lấy độ đo tại Z nhỏ nhất trong đó."""
    rows = []
    for Z in Z_GRID:
        model.set_Z(float(Z))
        rows.append((float(Z), model.n_clusters_, evaluate_dpa(y, model.labels_, model.labels_halo_)))
    halo = [round(r["NMI_halo"], 3) for _, _, r in rows]
    best = max(halo)
    z_best = [z for (z, _, _), h in zip(rows, halo) if h == best]
    _, n_clusters, metrics = next(r for r in rows if r[0] == z_best[0])
    return z_best[0], z_best[-1], n_clusters, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("datasets", nargs="*", choices=DATASETS, help="mặc định: cả năm bộ")
    parser.add_argument("--out", default=str(ROOT / "results" / "border_rule.csv"))
    args = parser.parse_args()
    datasets = args.datasets or DATASETS

    original = C.find_border_points
    out = []
    try:
        for name in datasets:
            data = load_dataset(name)
            model = DPA(Z=0.5, density="pak", k_max=1000).fit(data.X)
            for rule, fn in RULES.items():
                C.find_border_points = fn
                model.prelim_ = C.preliminary_clustering(model.density_, data.X, metric=model.metric)
                z_lo, z_hi, n_clusters, m = sweep(model, data.y)
                row = {
                    "dataset": name, "rule": rule, "Z_best_lo": z_lo, "Z_best_hi": z_hi,
                    "n_clusters": n_clusters, "NMI_dpa": round(m["NMI_dpa"], 3),
                    "NMI_halo": round(m["NMI_halo"], 3), "FNR_halo": round(m["FNR_halo"], 3),
                    "FPR_halo": round(m["FPR_halo"], 3),
                }
                out.append(row)
                print(
                    f"{name:6s} {rule:13s} Z_best [{z_lo}, {z_hi}]  cụm {n_clusters}  "
                    f"NMI_dpa {row['NMI_dpa']:.3f}  NMI_halo {row['NMI_halo']:.3f}  "
                    f"FNR {row['FNR_halo']:.3f}  FPR {row['FPR_halo']:.3f}",
                    flush=True,
                )
            C.find_border_points = original
    finally:
        C.find_border_points = original

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
    print(f"Đã ghi {args.out}")


if __name__ == "__main__":
    main()
