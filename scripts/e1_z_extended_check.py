"""Kiểm tra bổ sung cho lượt E1 của EXP03: quét V1, V2 và PAk với Z từ 0,5 tới 8,0.

Lưới Z đã duyệt của EXP03 dừng ở 4,0. V2 giữ log mật độ PAk nhưng dùng sai số 1/sqrt(k̂), chỉ
bằng khoảng một nửa sai số của PAk, nên V2 ở mức Z gần giống PAk ở mức Z/2 và chưa đạt đúng số
cụm trên SPIR2, SPIR3 và HORSE trong lưới đó. Script này mở rộng lưới để so NMI_halo khi các cấu
hình cùng cho đúng số cụm (các ô có dấu † ở bảng tab:halo-e1, mục 04d của báo cáo).

Kết quả KHÔNG thuộc bundle results/exp03/e1/ (360 tổ hợp) và không được ghi lên W&B. Script dùng
lại các hàm của scripts/exp03.py, không sửa src/. Trên phần lưới chung 0,5-4,0, mọi dòng được đối
chiếu với results/exp03/core và results/exp03/e1; lệch thì script dừng.

Chạy từ thư mục gốc của repo, khoảng 3 phút, cần khoảng 2,5 GB RAM trống::

    python -m scripts.e1_z_extended_check

Kết quả in ra màn hình và ghi vào ``results/e1_z_extended.csv``.
"""
from __future__ import annotations

import csv
import gc

import numpy as np

from scripts.exp03 import (E1, K_MAX, METRIC, ROOT, approved_plan, composed_fit, csv_rows,
                           make_variant, memory_gate)
from src.data import load_dataset
from src.density import compute_neighbors, pak_density
from src.metrics import evaluate_dpa

Z_GRID = np.round(np.arange(5, 81) / 10, 1)
TRUE_K = {"CLUS8": 8, "SPIR2": 2, "AGGR": 7, "SPIR3": 3, "HORSE": 3}
METRICS = ("NMI_dpa", "NMI_halo", "FNR_halo", "FPR_halo")
OUTPUT = ROOT / "results" / "e1_z_extended.csv"


def published_rows():
    """Các dòng đã xác minh của core (PAk) và E1, theo khoá (bộ, cấu hình, Z)."""
    rows = [row for kind in ("core", "e1")
            for row in csv_rows(ROOT / "results" / "exp03" / kind / "sweep.csv")]
    return {(row["dataset"], row["config"], round(float(row["Z"]), 1)): row for row in rows}


def sweep_dataset(name, plan, published):
    ds = load_dataset(name)
    memory_gate(len(ds.X), K_MAX, phase=f"{name} neighbour graph")
    pak = pak_density(ds.X, k_max=K_MAX, neighbors=compute_neighbors(ds.X, K_MAX, metric=METRIC))
    rows = []
    for cfg in ("pak", *E1):
        density = pak if cfg == "pak" else make_variant(pak, cfg)
        model, _ = composed_fit(ds, density, plan)
        for z in map(float, Z_GRID):
            model.set_Z(z)
            scores = evaluate_dpa(ds.y, model.labels_, model.labels_halo_)
            row = dict(dataset=name, config=cfg, Z=z, n_clusters=int(model.n_clusters_),
                       **{key: float(scores[key]) for key in METRICS})
            known = published.get((name, cfg, z))
            if (known is None) != (z > 4.0):
                raise RuntimeError(f"Thiếu hoặc thừa dòng đối chiếu: {name}, {cfg}, Z={z}")
            if known and (int(known["n_clusters"]) != row["n_clusters"] or any(
                    abs(float(known[key]) - row[key]) > 1e-9 for key in METRICS)):
                raise RuntimeError(f"Lệch với bundle EXP03: {name}, {cfg}, Z={z}")
            rows.append(row)
        del model, density
        gc.collect()
    return rows


def main():
    plan, published, rows = approved_plan("e1"), published_rows(), []
    for name in plan.datasets:
        rows += sweep_dataset(name, plan, published)
        print(f"{name}: khớp bundle EXP03 trên lưới 0,5-4,0", flush=True)
    with open(OUTPUT, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Đã ghi {len(rows)} dòng vào {OUTPUT.relative_to(ROOT)}\n\nNMI_halo khi đúng số cụm:")
    for name, true_k in TRUE_K.items():
        for cfg in ("pak", *E1):
            correct = [r for r in rows
                       if (r["dataset"], r["config"], r["n_clusters"]) == (name, cfg, true_k)]
            values = sorted({round(r["NMI_halo"], 3) for r in correct})
            print(f"  {name} {cfg}: {values}, Z từ {correct[0]['Z']} tới {correct[-1]['Z']}")


if __name__ == "__main__":
    main()
