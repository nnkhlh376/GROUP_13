"""Regenerate EXP03 tables and figures from the sweep and saved diagnostic arrays."""
from __future__ import annotations

from itertools import groupby
from operator import itemgetter

import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import rankdata

from scripts.exp03 import (
    BOUNDS, E1, FIGURES, FIXED, PAPER_Z, SYNTHETIC_DATASETS, Z_GRID, best_rows, csv_rows,
)

COLORS = dict(zip(("pak", *FIXED, *E1),
                  ("#155b51", "#b4502b", "#9b7520", "#405f9d", "#783b70", "#577f9b", "#803d67")))
LABELS = {"pak": "PAk", **{cfg: f"kNN k={k}" for cfg, k in FIXED.items()},
          E1[0]: "V1 kNN thích nghi", E1[1]: "V2 PAk với sai số kNN"}


def groups(path):
    rows = csv_rows(path / "sweep.csv")
    index = {}
    for row in rows:
        for field in ("Z", *BOUNDS):
            row[field] = float(row[field])
        row["n_clusters"] = int(row["n_clusters"])
        index.setdefault((row["dataset"], row["config"]), []).append(row)
    return {key: sorted(values, key=itemgetter("Z")) for key, values in index.items()}


def interval(values, grid):
    positions = [grid.index(z) for z in values]
    gap = any(b - a > 1 for a, b in zip(positions, positions[1:]))
    return f"[{values[0]:.1f}, {values[-1]:.1f}]" + (" (có khoảng trống)" if gap else "")


def stats(rows):
    grid = [row["Z"] for row in rows]
    best = best_rows(rows)
    selected = best[0]
    zbest = [row["Z"] for row in best]
    rounded = np.round([row["NMI_halo"] for row in rows], 3)
    z90 = [z for z, score in zip(grid, rounded) if score >= .9 * rounded.max()]
    target = SYNTHETIC_DATASETS[selected["dataset"]].n_clusters
    correct = [row["n_clusters"] == target for row in rows]
    longest = max((len(list(run)) for value, run in groupby(correct) if value), default=0)
    step = grid[1] - grid[0] if len(grid) > 1 else .1
    boundary = {(True, True): "cả hai", (True, False): "dưới", (False, True): "trên",
                (False, False): "—"}[grid[0] in zbest, grid[-1] in zbest]
    return dict(Zbest=interval(zbest, grid), Z90=interval(z90, grid), selected=selected,
                width_Z90=len(z90) * step, correct_count_fraction=np.mean(correct),
                longest_correct_run=longest * step, boundary=boundary,
                **{f"mean_{name}": np.mean([row[name] for row in rows])
                   for name in ("NMI_dpa", "ACC", "ARI")})


def table(title, headers, rows):
    def display_cell(value):
        if value is None or value == "":
            return "—"
        return f"{value:.3f}" if isinstance(value, (float, np.floating)) else str(value)

    lines = [f"## {title}", "", "| " + " | ".join(headers) + " |",
             "| " + " | ".join(["---"] * len(headers)) + " |"]
    for row in rows:
        lines.append("| " + " | ".join(display_cell(value) for value in row) + " |")
    return "\n".join(lines)


def median_error_sum(archive, ds, cfg):
    errors = archive[f"{ds}__{cfg}__errors"]
    return float(np.median(errors)) if errors.size else None


def thresholds(rows, archive, ds, cfg):
    if cfg in FIXED:
        return [float(row["T_eff"]) for row in rows]
    error = median_error_sum(archive, ds, cfg)
    return [row["Z"] * error for row in rows] if error is not None else []


def core_tables(index, diagnostics, archive):
    summaries = {key: stats(rows) for key, rows in index.items()}
    datasets = list(dict.fromkeys(ds for ds, _ in index))
    configs = list(dict.fromkeys(cfg for _, cfg in index))
    t1, t2 = [], []
    for ds in datasets:
        fixed = [cfg for cfg in configs if cfg in FIXED]
        best_fixed = max(fixed, key=lambda cfg: summaries[ds, cfg]["selected"]["NMI_halo"]) if fixed else None
        for cfg in configs:
            row = summaries[ds, cfg]
            selected = row["selected"]
            label = LABELS[cfg] + (" (chọn theo nhãn thật)" if cfg == best_fixed else "")
            t1.append([ds, label, row["Zbest"], row["Z90"], selected["n_clusters"],
                       *(selected[metric] for metric in BOUNDS)])
            threshold = thresholds([selected], archive, ds, cfg)
            t2.append([ds, LABELS[cfg], row["mean_NMI_dpa"], row["mean_ACC"], row["mean_ARI"],
                       row["correct_count_fraction"], row["longest_correct_run"], row["width_Z90"],
                       row["boundary"], threshold[0] if threshold else None])
    t3a, t3b = [], []
    for name, score in (
        ("NMI_dpa trung bình trên lưới", lambda row: row["mean_NMI_dpa"]),
        ("NMI_halo tại Z đã chọn", lambda row: row["selected"]["NMI_halo"]),
    ):
        scores = np.array([[score(summaries[ds, cfg]) for cfg in configs] for ds in datasets])
        ranks = rankdata(-scores, axis=1, method="average").mean(axis=0)
        t3a.extend([name, LABELS[cfg], rank] for cfg, rank in zip(configs, ranks))
        deltas = []
        for ds, values in zip(datasets, scores):
            if "pak" not in configs or not any(cfg in FIXED for cfg in configs):
                continue
            pak = values[configs.index("pak")]
            fixed = [(cfg, value) for cfg, value in zip(configs, values) if cfg in FIXED]
            best = max(fixed, key=itemgetter(1))
            worst = min(fixed, key=itemgetter(1))
            k20 = pak - values[configs.index("knn20")] if "knn20" in configs else None
            deltas.append([k20, pak - best[1], pak - worst[1]])
            t3b.append([name, ds, k20, LABELS[best[0]], pak - best[1], LABELS[worst[0]], pak - worst[1]])
        if deltas:
            means = [np.mean(col) if all(value is not None for value in col) else None
                     for col in zip(*deltas)]
            t3b.append([name, "Trung bình", means[0], "", means[1], "", means[2]])
    fields = ("khat_q25", "khat_median", "khat_q75", "khat_censored_frac", "eps_q25", "eps_median",
              "eps_q75", "n_prelim", "n_contact_pairs", "zcrit_q10", "zcrit_median", "zcrit_q90",
              "spearman_logrho_vs_pak", "fit_seconds", "sweep_seconds", "peak_rss_mb")
    t4 = [[row["dataset"], LABELS[row["config"]],
           *(float(row[field]) if row[field] else None for field in fields)] for row in diagnostics]
    return [
        table("T1 – Chất lượng phân cụm tại Z đã chọn",
              ["Bộ dữ liệu", "Mật độ", "Zbest", "Z90%", "Số cụm", *BOUNDS], t1),
        table("T2 – Độ ổn định trên lưới và ngưỡng gộp tại Z đã chọn",
              ["Bộ dữ liệu", "Mật độ", "NMI_dpa trung bình", "ACC trung bình", "ARI trung bình", "Tỷ lệ Z cho đúng số cụm",
               "Khoảng Z liên tiếp dài nhất cho đúng số cụm", "Độ rộng Z90%", "Biên", "Tbest (nat)"], t2),
        table("T3 – Thứ hạng trên các bộ dữ liệu", ["Độ đo", "Mật độ", "Hạng trung bình"], t3a),
        table("T3 – Chênh lệch giữa PAk và kNN với k cố định", ["Độ đo", "Bộ dữ liệu", "Δ so với k=20",
              "k tốt nhất theo nhãn thật", "Δ so với k tốt nhất", "k kém nhất", "Δ so với k kém nhất"], t3b),
        table("T4 – Mật độ, cụm sơ bộ và chi phí tính toán",
              ["Bộ dữ liệu", "Mật độ", "k̂ Q1", "Trung vị k̂", "k̂ Q3", "Tỷ lệ k̂ đạt K",
               "ε Q1", "Trung vị ε", "ε Q3", "Tâm sơ bộ", "Cặp cụm tiếp xúc", "Zcrit P10",
               "Trung vị Zcrit", "Zcrit P90", "ρ Spearman so với PAk", "Khớp mô hình (giây)", "Quét Z (giây)",
               "RSS đỉnh của tiến trình (MiB)"], t4),
    ]


def e1_table(index, diagnostics, core_dir):
    combined = groups(core_dir) | index
    summaries = {key: stats(rows) for key, rows in combined.items()}
    counts = {(row["dataset"], row["config"]): int(row["n_prelim"])
              for row in csv_rows(core_dir / "diagnostics.csv") + diagnostics}
    contrasts = [(f"S1 ({LABELS[cfg]} → V1)", cfg, E1[0]) for cfg in FIXED]
    contrasts += [("S2 (V1 → V2)", *E1), ("S3 (V2 → PAk)", E1[1], "pak")]
    comparisons = []
    for ds in dict.fromkeys(ds for ds, _ in index):
        for label, start, end in contrasts:
            a, b = summaries[ds, start], summaries[ds, end]
            comparisons.append([ds, label, b["mean_NMI_dpa"] - a["mean_NMI_dpa"],
                                b["selected"]["NMI_halo"] - a["selected"]["NMI_halo"],
                                counts[ds, end] - counts[ds, start]])
    return table("T5 – Đối chiếu theo thứ tự thay thành phần",
                 ["Bộ dữ liệu", "Bước thay thành phần", "Δ NMI_dpa trung bình", "Δ NMI_halo tại Z đã chọn",
                  "Δ số tâm sơ bộ"], comparisons)


def plot_figures(directory, index, diagnostics, archive):
    datasets = list(dict.fromkeys(ds for ds, _ in index))
    configs = list(dict.fromkeys(cfg for _, cfg in index))
    fig1, ax1 = plt.subplots(len(datasets), 4, figsize=(13, 2.7 * len(datasets)),
                             squeeze=False, layout="constrained")
    fig2, ax2 = plt.subplots(len(datasets), 1, figsize=(7, 2.7 * len(datasets)),
                             squeeze=False, layout="constrained")
    fig3, ax3 = plt.subplots(len(datasets), 1, figsize=(7, 2.7 * len(datasets)),
                             squeeze=False, layout="constrained")
    fig4, ax4 = plt.subplots(len(datasets), 2, figsize=(10, 2.7 * len(datasets)),
                             squeeze=False, layout="constrained")
    fig5, ax5 = plt.subplots(len(datasets), 1, figsize=(7, 2.7 * len(datasets)),
                             squeeze=False, layout="constrained")
    fig6, ax6 = plt.subplots(len(datasets), 2, figsize=(11, 2.7 * len(datasets)),
                             squeeze=False, layout="constrained")
    diag = {(row["dataset"], row["config"]): row for row in diagnostics}
    for i, ds in enumerate(datasets):
        true_count = SYNTHETIC_DATASETS[ds].n_clusters
        ax2[i, 0].axhline(true_count, color="#444444", ls=":", label="Số cụm thật")
        ax5[i, 0].axvspan(Z_GRID[0], Z_GRID[-1], color="#cccccc", alpha=.25)
        for ax in ax1[i]:
            ax.axvspan(*PAPER_Z[ds], color="#cccccc", alpha=.35)
        ax1[i, 0].set_ylabel(ds)
        for j, metric in enumerate(("NMI_halo", "NMI_dpa", "ACC", "ARI")):
            ax1[i, j].set(xlabel="Z", title=metric)
        for j, cfg in enumerate(configs):
            rows = index[ds, cfg]
            zs = [row["Z"] for row in rows]
            label, color = LABELS[cfg], COLORS[cfg]
            for ax, metric in zip(ax1[i], ("NMI_halo", "NMI_dpa", "ACC", "ARI")):
                ax.plot(zs, [row[metric] for row in rows], color=color, label=label)
            ax2[i, 0].plot(zs, [row["n_clusters"] for row in rows], color=color, label=label)
            t = thresholds(rows, archive, ds, cfg)
            if t:
                ax3[i, 0].plot(t, [row["NMI_halo"] for row in rows], color=color, label=label)
            prefix = f"{ds}__{cfg}__"
            if cfg not in FIXED:
                counts = np.bincount(archive[prefix + "k_hat"])
                ax4[i, 0].stairs(counts, color=color, label=label)
                eps = np.sort(archive[prefix + "log_rho_err"])
                ax4[i, 1].step(eps, np.arange(1, len(eps) + 1) / len(eps), where="post",
                               color=color, label=label)
            z = np.sort(np.min(archive[prefix + "gaps"] / archive[prefix + "errors"], axis=1))
            if len(z):
                ax5[i, 0].step(z, np.arange(1, len(z) + 1) / len(z), where="post",
                               color=color, label=label)
            entry = diag[ds, cfg]
            ax6[i, 0].bar(j, float(entry["fit_seconds"]), color=color)
            ax6[i, 1].bar(j, float(entry["peak_rss_mb"]), color=color, alpha=.40)
            ax6[i, 1].scatter(j, float(entry["rss_max_sampled_mb"]), color=color, marker="_", s=100)
        for cfg, k in FIXED.items():
            for ax, location in ((ax4[i, 0], k), (ax4[i, 1], 1 / np.sqrt(k))):
                ax.axvline(location, ls=":", color=COLORS[cfg], label=LABELS[cfg])
        ax2[i, 0].set(xlabel="Z", ylabel=f"{ds}\nSố cụm", yscale="log")
        ax3[i, 0].set(xlabel="Ngưỡng gộp hiệu dụng (nat)", ylabel=f"{ds}\nNMI_halo")
        ax4[i, 0].set(xlabel="Số láng giềng thích nghi k̂", ylabel=f"{ds}\nSố điểm")
        ax4[i, 1].set(xlabel="Sai số chuẩn của log mật độ ε", ylabel="Tỷ lệ tích lũy thực nghiệm")
        ax5[i, 0].set(xlabel="Giá trị tới hạn của Z", ylabel=f"{ds}\nTỷ lệ tích lũy thực nghiệm")
        ax6[i, 0].set(ylabel=f"{ds}\nKhớp mô hình (giây)")
        ax6[i, 1].set(ylabel="RSS của tiến trình (MiB)")
        for ax in ax6[i]:
            ax.set_xticks(range(len(configs)), [LABELS[cfg] for cfg in configs], rotation=15)
    for ax in (ax1[0, 0], ax2[0, 0], ax3[0, 0], ax4[0, 1], ax5[0, 0]):
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize=7)
    fig1.suptitle("F1 – Độ đo theo Z. Vùng tô là khoảng Zbest trong Bảng 1 của bài báo")
    fig2.suptitle("F2 – Số cụm cuối theo Z")
    fig3.suptitle("F3 – NMI_halo theo ngưỡng gộp hiệu dụng")
    fig4.suptitle("F4 – Số láng giềng thích nghi và sai số mật độ")
    fig5.suptitle("F5 – Z tới hạn tại các cặp cụm sơ bộ. Vùng tô là lưới khảo sát")
    fig6.suptitle("F6 – Thời gian khớp và bộ nhớ. Cột là đỉnh RSS, vạch là RSS lớn nhất ghi khi quét Z")
    directory.mkdir(exist_ok=True)
    for fig, filename in zip((fig1, fig2, fig3, fig4, fig5, fig6), FIGURES):
        fig.savefig(directory / f"{filename}.png", dpi=140)
        plt.close(fig)


def generate_report(directory, plan, *, core_dir=None, output_directory=None):
    output = directory if output_directory is None else output_directory
    index = groups(directory)
    diagnostics = csv_rows(directory / "diagnostics.csv")
    with np.load(directory / "distributions.npz", allow_pickle=False) as archive:
        tables = ([e1_table(index, diagnostics, core_dir)] if plan.kind == "e1"
                  else core_tables(index, diagnostics, archive))
        plot_figures(output / "figures", index, diagnostics, archive)
    notes = ("Z điều khiển phép gộp cụm. Chọn Z nhỏ nhất trong nhóm có NMI_halo làm tròn "
             "đến ba chữ số thập phân cao nhất. Cấu hình k cố định tốt nhất được chọn theo "
             "nhãn đánh giá. Với cấu hình thích nghi, ngưỡng hiển thị dùng trung vị của "
             "các ngưỡng tại hai đầu của từng cặp cụm sơ bộ tiếp xúc.")
    summary = f"{notes}\n\n" + "\n\n".join(tables) + "\n"
    (output / "summary.md").write_bytes(summary.encode("utf-8"))
