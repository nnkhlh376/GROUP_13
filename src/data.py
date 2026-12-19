"""Tải 5 bộ dữ liệu tổng hợp từ DADApy (kiểm tra SHA-256, xem README) và tập Digits của sklearn.

Phụ trách: C.

Cách dùng::

    from src.data import load_dataset
    ds = load_dataset("SPIR2")      # đọc từ data/raw/, tự tải lại nếu thiếu
    ds.X.shape, ds.y.shape          # (38358, 2), (38358,)

Quy ước nhãn: cụm thật đánh số 0..K−1, điểm nhiễu mang nhãn −1.
Bản sao lưu dữ liệu có sẵn trong ``data/raw/`` (đã commit); file thiếu hoặc hỏng sẽ được tải lại.
Mọi file được kiểm tra SHA-256 mỗi lần đọc,
nên notebook luôn chạy trên đúng dữ liệu đã ghi trong README.
"""

from __future__ import annotations

import hashlib
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DADAPY_COMMIT = "947c05da90dfcffa8e642bf9ce4a238286ef2edc"
"""Commit của DADApy được cố định để dữ liệu không đổi theo thời gian."""

BASE_URL = (
    "https://raw.githubusercontent.com/sissa-data-science/DADApy/"
    f"{DADAPY_COMMIT}/examples/datasets"
)

DEFAULT_DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
"""Thư mục lưu dữ liệu mặc định: ``<repo>/data/raw``."""


@dataclass(frozen=True)
class DatasetSpec:
    """Thông tin một bộ dữ liệu tổng hợp, khớp với bảng "Dữ liệu" trong README."""

    coords_file: str
    labels_file: str
    n_samples: int
    n_clusters: int
    coords_sha256: str
    labels_sha256: str


SYNTHETIC_DATASETS: dict[str, DatasetSpec] = {
    "CLUS8": DatasetSpec(
        "Fig1.dat", "gt_F1.txt", 20_000, 8,
        "e5bf7448a1ca31a03838b99fe5171ab36c996bf3289ba3aab3d2d5dbb33f38bb",
        "aa961a242624e60bd13fb83a34abd978c51a803f45e678b9767c97faafb67e02",
    ),
    "SPIR2": DatasetSpec(
        "Fig2.dat", "gt_F2.txt", 38_358, 2,
        "6468935be3e8831f6a070513ad9bbea6b44475007dd5cb1c5c0bfac72ffdadc4",
        "a34fbd9845aa79c542e87d97107d607a283ea6c34f7b32816869cf11758e41dc",
    ),
    "AGGR": DatasetSpec(
        "FigS2.dat", "gt_FS2.txt", 20_000, 7,
        "b22ac3955a6d6d756384c7a958ffd401bd405887ac23483ef343f62406e3bf1d",
        "6413c7e37a3832ccc3a0733efc765aca36a499b57aa50a00dffb2cc5c4d7c821",
    ),
    "SPIR3": DatasetSpec(
        "FigS3.dat", "gt_FS3.txt", 20_000, 3,
        "2e092b7053469ceadde3d9d03b18de7c7522ffeb69494f4b80fd764ba6dbeb02",
        "0f8284b447505ce85e73e50e9f63a5c657425a364e477e3c9ff2b241324cf1bd",
    ),
    "HORSE": DatasetSpec(
        "FigS4.dat", "gt_FS4.txt", 20_000, 3,
        "3b11158409315541feb99f8412afef8ad7a767c34488d9aa0bb4c4c9422625b6",
        "100a9fc689ed402c53413e6b60b8c3be0b8f2695367127852aa2e829b32869b8",
    ),
}

DATASET_NAMES: tuple[str, ...] = (*SYNTHETIC_DATASETS, "DIGITS")
"""Tên mọi bộ dữ liệu ``load_dataset`` nhận: 5 bộ tổng hợp (EXP01–03) và DIGITS (EXP04)."""


@dataclass(frozen=True)
class Dataset:
    """Một bộ dữ liệu đã nạp.

    Attributes:
        name: tên bộ dữ liệu, ví dụ ``"SPIR2"``.
        X: mảng (N, D) kiểu float64.
        y: mảng (N,) kiểu int, nhãn thật; −1 là nhiễu.
    """

    name: str
    X: np.ndarray
    y: np.ndarray

    @property
    def n_clusters(self) -> int:
        """Số cụm thật, không tính nhãn nhiễu −1."""
        return int(np.unique(self.y[self.y >= 0]).size)

    @property
    def noise_fraction(self) -> float:
        """Tỉ lệ điểm nhiễu (nhãn −1)."""
        return float(np.mean(self.y < 0))


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _fetch(filename: str, expected_sha256: str, data_dir: Path) -> Path:
    """Trả về đường dẫn file đã kiểm tra SHA-256; tải về nếu chưa có hoặc file cũ bị hỏng."""
    path = data_dir / filename
    if path.exists() and _sha256(path) == expected_sha256:
        return path

    data_dir.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    url = f"{BASE_URL}/{filename}"
    try:
        with urllib.request.urlopen(url, timeout=60) as resp, open(tmp, "wb") as out:
            while chunk := resp.read(1 << 20):
                out.write(chunk)
        actual = _sha256(tmp)
        if actual != expected_sha256:
            raise ValueError(
                f"SHA-256 của {filename} không khớp: mong đợi {expected_sha256}, nhận được {actual}. "
                f"Kiểm tra lại URL {url}."
            )
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return path


def download_all(data_dir: str | Path | None = None) -> None:
    """Tải trước cả 5 bộ dữ liệu tổng hợp (tiện khi chuẩn bị chạy offline)."""
    for name in SYNTHETIC_DATASETS:
        load_dataset(name, data_dir)


def load_dataset(name: str, data_dir: str | Path | None = None) -> Dataset:
    """Nạp một bộ dữ liệu theo tên.

    Args:
        name: một trong ``DATASET_NAMES`` (không phân biệt hoa thường).
        data_dir: thư mục lưu file tải về; mặc định ``data/raw`` trong repo. Không dùng cho DIGITS.

    Returns:
        Dataset với X kiểu float64 và y kiểu int.

    Raises:
        KeyError: tên không có trong ``DATASET_NAMES``.
        ValueError: file tải về sai SHA-256, hoặc số điểm không khớp README.
    """
    key = name.upper()
    if key == "DIGITS":
        return _load_digits()
    if key not in SYNTHETIC_DATASETS:
        raise KeyError(f"Không có bộ dữ liệu {name!r}. Chọn một trong: {', '.join(DATASET_NAMES)}.")

    spec = SYNTHETIC_DATASETS[key]
    folder = Path(data_dir) if data_dir is not None else DEFAULT_DATA_DIR
    X = np.loadtxt(_fetch(spec.coords_file, spec.coords_sha256, folder), dtype=np.float64)
    y = np.loadtxt(_fetch(spec.labels_file, spec.labels_sha256, folder), dtype=np.int64)

    if X.shape[0] != spec.n_samples or y.shape != (spec.n_samples,):
        raise ValueError(
            f"{key}: mong đợi {spec.n_samples} điểm, nhận X {X.shape}, y {y.shape}."
        )
    return Dataset(key, X, y)


def _load_digits() -> Dataset:
    """sklearn Digits: 1.797 ảnh 8×8 (64 chiều), 10 lớp, không có nhiễu. Không chuẩn hoá."""
    from sklearn.datasets import load_digits

    bunch = load_digits()
    return Dataset("DIGITS", bunch.data.astype(np.float64), bunch.target.astype(np.int64))
