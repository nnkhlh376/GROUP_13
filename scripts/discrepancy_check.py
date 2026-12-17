"""Kiểm tra nguồn sai lệch giữa Bảng 1, Hình 6B của bài và kết quả của nhóm (mục 04c của báo cáo).

Bắt đầu từ cấu hình của nhóm, mỗi dòng đổi thêm đúng một lựa chọn mà bài không nói rõ:

- ``nhom``: quy tắc điểm biên theo từng cặp cụm, d ước lượng bằng TWO-NN, như notebook 01;
- ``mot_ung_vien``: mỗi điểm chỉ xét láng giềng gần nhất không cùng cụm, như DADApy (viết lại từ
  mô tả, không chép mã);
- ``d2``: thêm d = 2, tức d của TWO-NN làm tròn thành số nguyên;
- ``nmi_hinh_hoc``: thêm NMI chuẩn hoá bằng trung bình nhân, mặc định của scikit-learn trước 0.22.

``NMI_6B_Z3`` là NMI tại Z = 3 theo cách chấm suy ra từ Hình 6B của bài: bỏ các điểm nhiễu thật,
giữ halo làm một nhãn.

Script chỉ thay hàm điểm biên trong bộ nhớ, không sửa ``src/`` và không ghi W&B. Dòng ``nhom`` được
đối chiếu với ``results/table1_sweep_pak.csv``; lệch thì script dừng. Chạy từ thư mục gốc của repo,
khoảng 5 phút::

    python -m scripts.discrepancy_check

Kết quả ghi vào ``results/discrepancy_check.csv``.
"""
from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
from sklearn.metrics import normalized_mutual_info_score

import src.clustering as clustering
from src.data import load_dataset
from src.density import compute_neighbors, pak_density
from src.metrics import evaluate_dpa

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "discrepancy_check.csv"
DATASETS = ("CLUS8", "SPIR2", "AGGR", "SPIR3", "HORSE")
K_MAX = 1000
Z_GRID = np.round(np.arange(5, 41) / 10, 1)
STEPS = (  # tên, quy tắc một ứng viên, d, cách chuẩn hoá NMI
    ("nhom", False, None, "arithmetic"),
    ("mot_ung_vien", True, None, "arithmetic"),
    ("d2", True, 2.0, "arithmetic"),
    ("nmi_hinh_hoc", True, 2.0, "geometric"),
)


def border_single_candidate(density, labels):
    """Điểm biên khi mỗi điểm chỉ có một ứng viên; cùng định dạng với ``find_border_points``."""
    rows, found = density.neighbors.indices, []
    for i, own in enumerate(labels):
        near = rows[i, : density.k_hat[i]]
        foreign = near[labels[near] != own]
        if len(foreign):
            j = foreign[0]
            near_j = rows[j, : density.k_hat[j]]
            back = near_j[labels[near_j] == own]
            if len(back) and back[0] == i:
                found.append((i, labels[j]))
    return np.asarray(found, dtype=int).reshape(-1, 2)


def preliminary(density, X, single):
    original = clustering.find_border_points
    if single:
        clustering.find_border_points = border_single_candidate
    try:
        return clustering.preliminary_clustering(density, X)
    finally:
        clustering.find_border_points = original


def score(y, merged, average):
    scores = evaluate_dpa(y, merged.labels, merged.labels_halo)
    real = y != -1

    def nmi(mask, labels):
        return normalized_mutual_info_score(y[mask], labels[mask], average_method=average)

    if average != "arithmetic":
        scores.update(NMI_dpa=nmi(real, merged.labels),
                      NMI_halo=nmi(np.ones(len(y), dtype=bool), merged.labels_halo))
    return {**scores, "NMI_6B": nmi(real, merged.labels_halo)}


def summarise(name, step, d, rows):
    """[Z_best] theo NMI_halo làm tròn 3 chữ số, [Z_90%] theo giá trị gốc, như notebook 01."""
    halo = [r["NMI_halo"] for r in rows]
    best = [round(h, 3) == round(max(halo), 3) for h in halo]
    good = [h >= 0.9 * max(halo) for h in halo]
    at_best = rows[best.index(True)]
    return dict(dataset=name, step=step, intrinsic_dim=round(d, 4),
                Z_best_lo=Z_GRID[best][0], Z_best_hi=Z_GRID[best][-1],
                Z_90_lo=Z_GRID[good][0], Z_90_hi=Z_GRID[good][-1],
                n_clusters=at_best["n_clusters"],
                **{k: round(at_best[k], 4) for k in ("NMI_dpa", "NMI_halo", "FNR_halo", "FPR_halo")},
                NMI_6B_Z3=round(rows[list(Z_GRID).index(3.0)]["NMI_6B"], 4))


def check_published(name, rows):
    with open(ROOT / "results" / "table1_sweep_pak.csv", encoding="utf-8", newline="") as handle:
        published = [r for r in csv.DictReader(handle) if r["dataset"] == name]
    if len(published) != len(rows) or any(
            abs(float(old[key]) - new[key]) > 1e-9 for old, new in zip(published, rows)
            for key in ("n_clusters", "NMI_dpa", "NMI_halo", "FNR_halo", "FPR_halo")):
        raise RuntimeError(f"{name}: cấu hình của nhóm lệch với results/table1_sweep_pak.csv")


def main():
    out = []
    for name in DATASETS:
        data = load_dataset(name)
        graph = compute_neighbors(data.X, K_MAX)
        for step, single, d, average in STEPS:
            if step != "nmi_hinh_hoc":  # bước cuối chỉ đổi cách chấm, dùng lại phân cụm trước
                density = pak_density(data.X, intrinsic_dim=d, k_max=K_MAX, neighbors=graph)
                prelim = preliminary(density, data.X, single)
            rows = [score(data.y, clustering.merge_clusters(density, prelim, float(z)), average)
                    for z in Z_GRID]
            if step == "nhom":
                check_published(name, rows)
            out.append(summarise(name, step, density.intrinsic_dim, rows))
            print(*out[-1].values(), flush=True)
    with open(OUTPUT, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, out[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(out)
    print(f"Đã ghi {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
