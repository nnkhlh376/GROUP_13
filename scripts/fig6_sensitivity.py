"""Thử các lựa chọn bài không nêu ở Hình 6, để tìm nguồn sai lệch của DPC, Spectral và Bayesian GMM.

- DPC: tỉ lệ láng giềng dùng để chọn d_c là 1%, 2% (bài) và 4%, trên CLUS8 và SPIR2.
- Spectral: kernel RBF mặc định của scikit-learn và đồ thị 10 láng giềng, trên cùng một mẫu 4.000
  điểm của SPIR2 và SPIR3 (kernel RBF dày không chạy được với dữ liệu đầy đủ của SPIR2).
- Bayesian GMM: số thành phần tối đa 5, 10, 20 (nhóm) và 50, trên CLUS8.

NMI bỏ các điểm nhiễu thật, như notebook 02. Không sửa ``src/``, không ghi W&B. Chạy từ thư mục
gốc của repo, khoảng 4 phút::

    python -m scripts.fig6_sensitivity

Kết quả ghi vào ``results/fig6_sensitivity.csv``.
"""
from __future__ import annotations

import csv
import warnings
from pathlib import Path

import numpy as np
from sklearn.cluster import SpectralClustering

from src.baselines.dpc import DPC
from src.baselines.sklearn_baselines import bayesian_gmm
from src.data import load_dataset
from src.metrics import nmi_dpa

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "results" / "fig6_sensitivity.csv"


def dpc_rows():
    for name in ("CLUS8", "SPIR2"):
        data = load_dataset(name)
        for fraction in (0.01, 0.02, 0.04):
            model = DPC(neighbor_fraction=fraction).fit(data.X)
            for k in range(1, 101):
                yield name, "DPC", f"d_c {fraction:.0%}", k, nmi_dpa(data.y, model.labels_for(k))


def spectral_rows():
    for name in ("SPIR2", "SPIR3"):
        data = load_dataset(name)
        rows = np.random.default_rng(0).choice(len(data.X), 4000, replace=False)
        for affinity in ("rbf", "nearest_neighbors"):
            for k in (2, 3, 5, 8, 10, 20, 30, 50, 100):
                labels = SpectralClustering(k, affinity=affinity, random_state=0).fit_predict(data.X[rows])
                yield name, "Spectral", f"{affinity}, 4000 điểm", k, nmi_dpa(data.y[rows], labels)


def gmm_rows():
    data = load_dataset("CLUS8")
    for k in (5, 10, 20, 50):
        labels = bayesian_gmm(data.X, float(np.exp(-12)), n_components=k)
        yield "CLUS8", "BayesianGMM", "ln gamma0 = -12", k, nmi_dpa(data.y, labels)


def main():
    warnings.filterwarnings("ignore", category=UserWarning)
    rows = [(*head, round(float(value), 4))
            for part in (dpc_rows, spectral_rows, gmm_rows) for *head, value in part()]
    with open(OUTPUT, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("dataset", "method", "setting", "n_clusters", "NMI"))
        writer.writerows(rows)
    for key in dict.fromkeys(r[:3] for r in rows):
        part = {r[3]: r[4] for r in rows if r[:3] == key}
        best = max(part, key=part.get)
        print(*key, f"| tốt nhất {part[best]:.3f} ở {best} cụm |",
              " ".join(f"{k}:{part[k]:.2f}" for k in part if k in (2, 5, 8, 10, 20, 50, 100)))
    print(f"Đã ghi {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
