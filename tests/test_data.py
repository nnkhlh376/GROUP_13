"""Test cho src/data.py (issue #6): số điểm, số cụm, tỉ lệ nhiễu khớp với bảng trong README."""

import urllib.error

import numpy as np
import pytest

from src import data
from src.data import DATASET_NAMES, SYNTHETIC_DATASETS, load_dataset

# Tỉ lệ nhiễu ghi trong README (làm tròn tới %).
NOISE_PERCENT = {"CLUS8": 26, "SPIR2": 14, "AGGR": 41, "SPIR3": 14, "HORSE": 37}


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    """Thư mục tải dùng chung cho cả module để mỗi file chỉ tải một lần."""
    return tmp_path_factory.mktemp("raw")


@pytest.mark.parametrize("name", list(SYNTHETIC_DATASETS))
def test_synthetic_shapes(name, data_dir):
    try:
        ds = load_dataset(name, data_dir)
    except urllib.error.URLError as e:  # chỉ bỏ qua khi không có mạng
        pytest.skip(f"Không tải được dữ liệu: {e}")

    spec = SYNTHETIC_DATASETS[name]
    assert ds.X.shape == (spec.n_samples, 2)
    assert ds.X.dtype == np.float64
    assert ds.y.shape == (spec.n_samples,)
    assert ds.n_clusters == spec.n_clusters
    assert set(np.unique(ds.y)) == {-1, *range(spec.n_clusters)}
    assert round(100 * ds.noise_fraction) == NOISE_PERCENT[name]


def test_digits():
    ds = load_dataset("digits")
    assert ds.X.shape == (1797, 64)
    assert ds.n_clusters == 10
    assert ds.noise_fraction == 0.0


def test_unknown_name():
    with pytest.raises(KeyError):
        load_dataset("MNIST")


def test_names():
    assert DATASET_NAMES == ("CLUS8", "SPIR2", "AGGR", "SPIR3", "HORSE", "DIGITS")


def test_cached_file_is_reused(data_dir, monkeypatch):
    """File đã có và đúng SHA-256 thì không tải lại."""
    try:
        load_dataset("AGGR", data_dir)
    except urllib.error.URLError as e:
        pytest.skip(f"Không tải được dữ liệu: {e}")

    def no_network(*args, **kwargs):
        raise AssertionError("Không được tải lại file đã có")

    monkeypatch.setattr(data.urllib.request, "urlopen", no_network)
    assert load_dataset("AGGR", data_dir).X.shape == (20_000, 2)


def test_sha256_mismatch_rejected(tmp_path, monkeypatch):
    """File tải về sai nội dung phải báo lỗi và không để lại file hỏng."""

    class FakeResponse:
        def __init__(self):
            self._chunks = [b"1.0 2.0\n", b""]

        def read(self, n):
            return self._chunks.pop(0)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setattr(data.urllib.request, "urlopen", lambda *a, **k: FakeResponse())
    with pytest.raises(ValueError, match="SHA-256"):
        load_dataset("SPIR2", tmp_path)
    assert list(tmp_path.iterdir()) == []
