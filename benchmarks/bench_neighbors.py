"""Benchmark RAM và thời gian các phép tính khoảng cách trên SPIR2 (issue #4).

Chạy từ thư mục gốc của repo::

    python -m benchmarks.bench_neighbors

Đo 4 thứ:
1. kNN bằng KD-tree với nhiều k_max (dùng cho compute_neighbors, PAk, TWO-NN).
2. Ma trận khoảng cách đầy đủ N×N: chỉ ước lượng dung lượng, không tạo thật.
3. δ của DPC tính theo khối (mỗi khối ``BLOCK`` dòng), không tạo ma trận N×N.
4. Đồ thị affinity kNN dạng sparse cho Spectral clustering.

RAM đỉnh đo bằng ``tracemalloc``: bắt được mọi mảng numpy, nhưng không tính bộ nhớ nội bộ
của cây KD-tree (C/Cython). Cây chỉ cỡ O(N·D) nên không ảnh hưởng kết luận.
"""

from __future__ import annotations

import platform
import statistics
import time
import tracemalloc

import numpy as np
from sklearn.metrics import pairwise_distances
from sklearn.neighbors import NearestNeighbors, kneighbors_graph

from src.data import load_dataset

K_MAX_VALUES = (50, 100, 200, 500)
BLOCK = 1000
REPEATS = 3
MB = 1024**2


def measure(fn, repeats=REPEATS):
    """Chạy fn ``repeats`` lần; trả về (trung vị thời gian giây, RAM đỉnh lớn nhất MB, kết quả cuối)."""
    times, peaks, out = [], [], None
    for _ in range(repeats):
        out = None
        tracemalloc.start()
        t0 = time.perf_counter()
        out = fn()
        times.append(time.perf_counter() - t0)
        peaks.append(tracemalloc.get_traced_memory()[1] / MB)
        tracemalloc.stop()
    return statistics.median(times), max(peaks), out


def knn(X, k_max):
    nn = NearestNeighbors(n_neighbors=k_max + 1, algorithm="kd_tree").fit(X)
    dist, idx = nn.kneighbors(X)
    return dist[:, 1:], idx[:, 1:]  # bỏ chính điểm đó (cột 0)


def dpc_delta_blockwise(X, rho, block=BLOCK):
    """δ_i = khoảng cách nhỏ nhất tới điểm có mật độ lớn hơn, tính theo khối dòng."""
    n = X.shape[0]
    delta = np.empty(n)
    for start in range(0, n, block):
        stop = min(start + block, n)
        D = pairwise_distances(X[start:stop], X)  # (block, N)
        higher = rho[None, :] > rho[start:stop, None]
        D[~higher] = np.inf
        delta[start:stop] = D.min(axis=1)
    top = np.isinf(delta)  # điểm mật độ cao nhất: δ = khoảng cách lớn nhất
    if top.any():
        delta[top] = pairwise_distances(X[top], X).max(axis=1)
    return delta


def main():
    ds = load_dataset("SPIR2")
    X = ds.X
    n, d = X.shape
    print(f"# Benchmark SPIR2: N = {n}, D = {d}")
    print(f"Máy: {platform.processor() or platform.machine()}, Python {platform.python_version()}, "
          f"numpy {np.__version__}")
    print(f"Mỗi phép đo chạy {REPEATS} lần, lấy trung vị thời gian và RAM đỉnh lớn nhất.\n")

    print("## 1. kNN bằng KD-tree\n")
    print("| k_max | Thời gian (s) | RAM đỉnh (MB) | Kết quả distances+indices (MB) |")
    print("| --- | --- | --- | --- |")
    for k in K_MAX_VALUES:
        t, peak, (dist, idx) = measure(lambda: knn(X, k))
        size = (dist.nbytes + idx.nbytes) / MB
        print(f"| {k} | {t:.2f} | {peak:.0f} | {size:.0f} |")

    print("\n## 2. Ma trận khoảng cách đầy đủ N×N (chỉ ước lượng)\n")
    full_gb = n * n * 8 / 1024**3
    print(f"N² × 8 byte = {full_gb:.1f} GB (float64); nửa trên tam giác "
          f"(scipy pdist) = {full_gb / 2:.1f} GB.\n")

    print(f"## 3. δ của DPC theo khối {BLOCK} dòng\n")
    dist, _ = knn(X, 10)
    rho = 1.0 / dist[:, -1]  # mật độ kNN thô, chỉ để có thứ tự mật độ
    t, peak, _ = measure(lambda: dpc_delta_blockwise(X, rho), repeats=1)
    print(f"Thời gian {t:.1f} s, RAM đỉnh {peak:.0f} MB "
          f"(1 khối = {BLOCK} × {n} × 8 byte ≈ {BLOCK * n * 8 / MB:.0f} MB).\n")

    print("## 4. Đồ thị affinity kNN sparse (Spectral)\n")
    print("| n_neighbors | Thời gian (s) | RAM đỉnh (MB) |")
    print("| --- | --- | --- |")
    for k in (10, 30):
        t, peak, _ = measure(lambda: kneighbors_graph(X, n_neighbors=k, include_self=False))
        print(f"| {k} | {t:.2f} | {peak:.0f} |")


if __name__ == "__main__":
    main()
