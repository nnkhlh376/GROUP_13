# Benchmark tìm láng giềng trên SPIR2 (issue #4)

Script: `benchmarks/bench_neighbors.py`. Chạy lại bằng `python -m benchmarks.bench_neighbors` từ thư mục gốc repo.
Đo ngày 08/12/2026 trên laptop của Linh (8 luồng CPU).

Máy: Intel64 Family 6 Model 189 Stepping 1, GenuineIntel, Python 3.12.10, numpy 2.2.0
Mỗi phép đo chạy 3 lần, lấy trung vị thời gian và RAM đỉnh lớn nhất.

### 1. kNN bằng KD-tree

| k_max | Thời gian (s) | RAM đỉnh (MB) | Kết quả distances+indices (MB) |
| --- | --- | --- | --- |
| 50 | 0.41 | 60 | 29 |
| 100 | 1.12 | 119 | 59 |
| 200 | 2.41 | 236 | 117 |
| 500 | 6.76 | 587 | 293 |

### 2. Ma trận khoảng cách đầy đủ N×N (chỉ ước lượng)

N² × 8 byte = 11.0 GB (float64); nửa trên tam giác (scipy pdist) = 5.5 GB.

### 3. δ của DPC theo khối 1000 dòng

Thời gian 16.0 s, RAM đỉnh 915 MB (1 khối = 1000 × 38358 × 8 byte ≈ 293 MB).

### 4. Đồ thị affinity kNN sparse (Spectral)

| n_neighbors | Thời gian (s) | RAM đỉnh (MB) |
| --- | --- | --- |
| 10 | 0.07 | 11 |
| 30 | 0.14 | 29 |


RAM đỉnh đo bằng `tracemalloc` (chỉ tính mảng numpy, không tính bộ nhớ nội bộ của KD-tree, cỡ O(N·D)).
RAM đỉnh của kNN gấp khoảng 2 lần kết quả vì sklearn trả về k_max + 1 cột rồi mới bỏ cột của chính điểm đó.

## Kết luận

1. **`compute_neighbors` không cần tính theo khối.** KD-tree với `k_max = 100` mất khoảng 1 s và khoảng 120 MB; kể cả `k_max = 500` cũng chỉ khoảng 7 s và 0,6 GB.
2. **`k_max` mặc định = 100** (giữ như bản nháp interface). Đủ rộng cho PAk mà vẫn nhẹ. Long có thể thử 200 nếu thấy nhiều điểm có k̂ chạm `k_max`.
3. **Không bao giờ tạo ma trận khoảng cách N×N** (11 GB, vượt RAM Colab miễn phí khoảng 12 GB). Áp dụng cho mọi module và baseline.
4. **DPC baseline (#14):** tính δ theo khối 1000 dòng: khoảng 16 s, RAM đỉnh khoảng 0,9 GB. Nếu Colab thiếu RAM thì giảm khối xuống 500.
5. **Spectral (#15):** dùng `affinity="precomputed_nearest_neighbors"` hoặc `"nearest_neighbors"` (ma trận sparse), không dùng `"rbf"` (dense N×N).
6. **DPA, bước gán nhãn ngoài `k_max` (B):** khi một điểm không có điểm g lớn hơn trong `k_max` láng giềng, tìm thêm bằng truy vấn theo khối hoặc truy vấn lại KD-tree cho riêng các điểm đó, không dùng ma trận N×N.
