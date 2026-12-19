# GROUP_13 – Tái hiện DPA (Density Peak Advanced)

Đồ án môn Khai thác dữ liệu, chủ đề [Phân cụm và ứng dụng](https://hcmus-cs-ta.github.io/lab-book/data-mining/projects/clustering-paper/).

**Bài báo:** M. d'Errico, E. Facco, A. Laio, A. Rodriguez, *Automatic topography of high-dimensional data sets by non-parametric Density Peak clustering*, Information Sciences, 2021. DOI: [10.1016/j.ins.2021.01.010](https://doi.org/10.1016/j.ins.2021.01.010) · Bản miễn phí: [arXiv:1802.10549](https://arxiv.org/abs/1802.10549) · PDF trong `paper/paper.pdf`.

Mã nguồn của tác giả ([DADApy](https://github.com/sissa-data-science/DADApy)) chỉ được dùng để đối chiếu kết quả; toàn bộ thuật toán do nhóm tự cài đặt.

## Thành viên và phân công

| Thành viên | MSSV | Vai trò | Module |
| --- | --- | --- | --- |
| Cao Hoàng Long | 24127442 | A – Ước lượng mật độ | `density.py` |
| Hoàng Yến Trang | 24127133 | B – Thuật toán phân cụm | `clustering.py`, `topography.py`, `model.py` |
| Nguyễn Khánh Linh | 24127197 | C – Thực nghiệm và tái lập | `intrinsic_dimension.py`, `data.py`, `metrics.py`, `baselines/`, `notebooks/` |

## Cấu trúc thư mục

```
├── README.md
├── Report.pdf                 # báo cáo IEEE, 10–15 trang
├── requirements.txt
├── paper/paper.pdf
├── src/
│   ├── intrinsic_dimension.py # C: TWO-NN
│   ├── density.py             # A: PAk, kNN k cố định
│   ├── clustering.py          # B: Heuristic 1–3, halo
│   ├── topography.py          # B: dendrogram
│   ├── model.py               # B: lớp DPA tích hợp
│   ├── data.py                # C: tải dữ liệu
│   ├── metrics.py             # C: độ đo
│   └── baselines/             # C: DPC, BayesianGMM, Spectral, HDBSCAN
├── notebooks/                 # Jupyter .ipynb, mỗi thực nghiệm một notebook (mở thẳng trên Colab)
├── scripts/                   # chạy và dựng bảng, hình cho EXP03
├── docs/                      # hướng dẫn chạy EXP03
├── tests/
├── data/raw/                  # bản sao lưu 5 bộ dữ liệu (SHA-256 ở mục Dữ liệu)
├── results/
└── report/
```

## Thực nghiệm

| ID | Nội dung | Notebook | Colab | W&B |
| --- | --- | --- | --- | --- |
| EXP01 | Tái hiện Bảng 1 | `01_table1_reproduction.ipynb` | [Colab](https://colab.research.google.com/github/nnkhlh376/GROUP_13/blob/main/notebooks/01_table1_reproduction.ipynb) | [EXP01](https://forge.coreweave.com/wandb/nklinh2410-i-h-c-qu-c-gia-tp-hcm/GROUP_13/workspace?nw=njo3qsxhby) |
| EXP02 | Tái hiện Hình 6 (5 bộ tổng hợp) | `02_figure6_reproduction.ipynb` | [Colab](https://colab.research.google.com/github/nnkhlh376/GROUP_13/blob/main/notebooks/02_figure6_reproduction.ipynb) | [EXP02](https://forge.coreweave.com/wandb/nklinh2410-i-h-c-qu-c-gia-tp-hcm/GROUP_13/workspace?nw=zhih4vk5tar) |
| EXP03 | Ablation: PAk so với kNN k cố định | `03_ablation_study.ipynb` | [Colab](https://colab.research.google.com/github/nnkhlh376/GROUP_13/blob/main/notebooks/03_ablation_study.ipynb) | [EXP03](https://forge.coreweave.com/wandb/nklinh2410-i-h-c-qu-c-gia-tp-hcm/GROUP_13/workspace?nw=ibuzop39w5j) |
| EXP04 | Dữ liệu mới: sklearn Digits | `04_new_dataset.ipynb` | [Colab](https://colab.research.google.com/github/nnkhlh376/GROUP_13/blob/main/notebooks/04_new_dataset.ipynb) | [EXP04](https://forge.coreweave.com/wandb/nklinh2410-i-h-c-qu-c-gia-tp-hcm/GROUP_13/workspace?nw=7jai3t2ssy3) |
| EXP05 | Tái hiện Hình 1C–E (CLUS8: điểm biên, yên ngựa, topography) | `05_figure1_clus8.ipynb` | [Colab](https://colab.research.google.com/github/nnkhlh376/GROUP_13/blob/main/notebooks/05_figure1_clus8.ipynb) | không ghi (chỉ vẽ hình) |

Project W&B của nhóm: https://forge.coreweave.com/wandb/nklinh2410-i-h-c-qu-c-gia-tp-hcm/GROUP_13 (public). Biểu đồ của mọi thực nghiệm xem ở view [GROUP_13 – thực nghiệm](https://forge.coreweave.com/wandb/nklinh2410-i-h-c-qu-c-gia-tp-hcm/GROUP_13/workspace?nw=udh8j0rm64i); cột W&B trong bảng trên mở view riêng của từng thực nghiệm. Mỗi thực nghiệm là một group; mỗi run ứng với một (phương pháp, bộ dữ liệu), mỗi giá trị tham số là một step.

**Run chính thức.** Các group W&B còn giữ run cũ. Số liệu trong báo cáo lấy từ các file trong `results/`; các run khớp với chúng là:

| Group | Run chính thức | Run cũ, bỏ qua |
| --- | --- | --- |
| EXP01, EXP02, EXP04 | Tạo ngày 17/12/2026 (chạy lại sau khi sửa Heuristic 2 ở #49) | Tạo ngày 15/12/2026, trước khi sửa |
| EXP03 (chính, 900 tổ hợp) | 25 run tạo từ 21:34 đến 21:43 ngày 17/12/2026 (giờ Việt Nam), ứng với `run_id` `20261217T143410574183Z-8afdc9b-core` trong `results/exp03/core/sweep.csv` | 18 run tạo từ 21:05 đến 21:10 cùng ngày, của lượt chạy đầu bị dừng giữa chừng |
| EXP03 (E1, V1 và V2) | 10 run tạo từ 00:54 ngày 18/12/2026 (giờ Việt Nam), tên kết thúc bằng `pak_adaptive_knn` (V1) hoặc `pak_logrho_eps_knn` (V2), ứng với `run_id` `20261217T175336602490Z-b7792e9-e1` trong `results/exp03/e1/sweep.csv`. Kiểm tra bổ sung với Z tới 8 (`scripts/e1_z_extended_check.py`, `results/e1_z_extended.csv`) không ghi W&B | — |

Bảng so sánh quy tắc điểm biên ở mục 04c của báo cáo được tạo bằng `python -m scripts.discrepancy_check` (mất khoảng 7 phút; ghi `results/discrepancy_check.csv`, không ghi W&B).

## Dữ liệu

5 bộ dữ liệu tổng hợp lấy từ DADApy, thư mục `examples/datasets`, cố định ở commit `947c05da90dfcffa8e642bf9ce4a238286ef2edc`. Notebook tự tải dữ liệu khi chạy; bản sao lưu nằm sẵn trong `data/raw/` (khớp SHA-256 bên dưới). Nhãn `-1` là điểm nhiễu.

| Bộ dữ liệu | File toạ độ | File nhãn | Số điểm | Số cụm | Nhiễu | SHA-256 toạ độ | SHA-256 nhãn |
| --- | --- | --- | --- | --- | --- | --- | --- |
| CLUS8 | `Fig1.dat` | `gt_F1.txt` | 20.000 | 8 | 26% | `e5bf7448a1ca31a03838b99fe5171ab36c996bf3289ba3aab3d2d5dbb33f38bb` | `aa961a242624e60bd13fb83a34abd978c51a803f45e678b9767c97faafb67e02` |
| SPIR2 | `Fig2.dat` | `gt_F2.txt` | 38.358 | 2 | 14% | `6468935be3e8831f6a070513ad9bbea6b44475007dd5cb1c5c0bfac72ffdadc4` | `a34fbd9845aa79c542e87d97107d607a283ea6c34f7b32816869cf11758e41dc` |
| AGGR | `FigS2.dat` | `gt_FS2.txt` | 20.000 | 7 | 41% | `b22ac3955a6d6d756384c7a958ffd401bd405887ac23483ef343f62406e3bf1d` | `6413c7e37a3832ccc3a0733efc765aca36a499b57aa50a00dffb2cc5c4d7c821` |
| SPIR3 | `FigS3.dat` | `gt_FS3.txt` | 20.000 | 3 | 14% | `2e092b7053469ceadde3d9d03b18de7c7522ffeb69494f4b80fd764ba6dbeb02` | `0f8284b447505ce85e73e50e9f63a5c657425a364e477e3c9ff2b241324cf1bd` |
| HORSE | `FigS4.dat` | `gt_FS4.txt` | 20.000 | 3 | 37% | `3b11158409315541feb99f8412afef8ad7a767c34488d9aa0bb4c4c9422625b6` | `100a9fc689ed402c53413e6b60b8c3be0b8f2695367127852aa2e829b32869b8` |

Dữ liệu mới (EXP04): `sklearn.datasets.load_digits` (1.797 mẫu, 64 chiều, 10 lớp), scikit-learn ≥ 1.3.

## Quy ước độ đo

- **NMI_dpa:** gán mọi điểm vào cụm (không halo), bỏ các điểm có nhãn thật `-1`.
- **NMI_halo:** tính trên mọi điểm; halo và nhiễu là một nhãn.
- **FNR_halo / FPR_halo:** tỉ lệ điểm nhiễu thật không bị gán halo / tỉ lệ điểm không nhiễu bị gán halo.
- **ACC:** Hungarian matching. **ARI:** bổ sung theo yêu cầu đề.
- Baseline (Hình 6): DPC, Spectral, BayesianGMM bỏ các điểm có nhãn thật `-1`. HDBSCAN trên 5 bộ tổng hợp tính trên mọi điểm, noise là một nhãn (mục 3.4: "in analogy to HDBSCAN"); trên Digits bỏ các điểm bị gán noise như bài làm với MNIST.

## Cài đặt và chạy

Python ≥ 3.9.

```bash
pip install -r requirements.txt
```

```bash
jupyter notebook notebooks/01_table1_reproduction.ipynb
```

## Notebook trên Colab

Notebook viết thẳng bằng Jupyter (`.ipynb`) và đăng trên Google Colab. Giảng viên đã đồng ý cách này (thay cho marimo/Molab) và cho dùng `matplotlib` để vẽ hình.

Link Colab có dạng `https://colab.research.google.com/github/nnkhlh376/GROUP_13/blob/main/notebooks/<tên>.ipynb` (repo phải public). Commit notebook **kèm output** để mở link là thấy kết quả ngay.

Ô đầu tiên của mọi notebook dùng chung đoạn sau: trên Colab thì clone repo và cài thư viện, trên máy thì thêm thư mục gốc repo vào `sys.path`. Dữ liệu tự tải khi chạy.

EXP03 dùng quy trình này và kiểm tra thêm commit khi chạy thử trên Colab. Xem [hướng dẫn chạy EXP03](docs/EXP03.md) để chạy smoke, xác minh kết quả và chuẩn bị bản nộp.

```python
import os, sys
if "google.colab" in sys.modules:
    if not os.path.exists("/content/GROUP_13"):
        !git clone -q https://github.com/nnkhlh376/GROUP_13.git /content/GROUP_13
    %cd /content/GROUP_13
    !pip install -q -r requirements.txt
ROOT = os.path.abspath("..") if os.path.basename(os.getcwd()) == "notebooks" else os.getcwd()
sys.path.insert(0, ROOT)
```
