# Benchmark tìm láng giềng trên SPIR2 (issue #4)

Script: `benchmarks/bench_neighbors.py`. Chạy lại bằng `python -m benchmarks.bench_neighbors` từ thư mục gốc repo.
Đo ngày 09/12/2026 trên laptop của Linh (8 luồng CPU).

Máy: Intel64 Family 6 Model 189 Stepping 1, GenuineIntel, Python 3.12.10, numpy 2.2.0
Mỗi phép đo chạy 3 lần, lấy trung vị thời gian và RAM đỉnh lớn nhất.

### 1. kNN bằng KD-tree

| k_max | Thời gian (s) | RAM đỉnh (MB) | Kết quả distances+indices (MB) |
| --- | --- | --- | --- |
| 50 | 0.62 | 60 | 29 |
| 100 | 1.10 | 119 | 59 |
| 200 | 2.15 | 236 | 117 |
| 500 | 5.95 | 587 | 293 |
| 1000 | 11.37 | 1172 | 585 |

### 2. Ma trận khoảng cách đầy đủ N×N (chỉ ước lượng)

N² × 8 byte = 11.0 GB (float64); nửa trên tam giác (scipy pdist) = 5.5 GB.

### 3. δ của DPC theo khối 1000 dòng

Thời gian 25.9 s, RAM đỉnh 915 MB (1 khối = 1000 × 38358 × 8 byte ≈ 293 MB).

### 4. Đồ thị affinity kNN sparse (Spectral)

| n_neighbors | Thời gian (s) | RAM đỉnh (MB) |
| --- | --- | --- |
| 10 | 0.27 | 11 |
| 30 | 0.48 | 29 |

### 5. Phân phối k̂ (d = 2, D_thr = 23.928, xét tới k = 1000)

Tỉ lệ điểm có k̂ ≥ k_max, tức bị cắt nếu chỉ lưu k_max láng giềng.

| Bộ dữ liệu | Trung vị k̂ | ≥ 100 | ≥ 200 | ≥ 500 | = 1000 |
| --- | --- | --- | --- | --- | --- |
| CLUS8 | 137 | 66.7% | 30.5% | 3.5% | 0.1% |
| SPIR2 | 124 | 65.0% | 22.1% | 1.8% | 0.0% |
| AGGR | 162 | 83.1% | 36.9% | 7.8% | 0.8% |
| SPIR3 | 96 | 46.9% | 3.0% | 0.1% | 0.0% |
| HORSE | 146 | 71.5% | 32.8% | 1.5% | 0.0% |

RAM đỉnh đo bằng `tracemalloc` (chỉ tính mảng numpy, không tính bộ nhớ nội bộ của KD-tree, cỡ O(N·D)).
RAM đỉnh của kNN gấp khoảng 2 lần kích thước kết quả, do các mảng tạm bên trong sklearn (kết quả tính theo từng khối rồi ghép lại, nên lúc ghép có hai bản cùng tồn tại). Cột thừa của chính điểm đó chỉ chiếm 1/(k_max + 1) và `dist[:, 1:]` là view, không sao chép.

Với d̂ từ TWO-NN như pipeline (d̂ từ 1,99 đến 2,03), trung vị k̂ là 136 / 122 / 163 / 94 / 147 và tỉ lệ k̂ ≥ 100 là 66,4% / 64,0% / 83,5% / 45,0% / 71,7% (cùng thứ tự bảng); tỉ lệ = 1000 không đổi. Báo cáo dùng các số này.

Mục 5 là bản kiểm tra nhanh chỉ gồm bước chọn k̂ (công thức (2), d = 2, k̂ = k − 1 với k là bước đầu tiên có D_k > D_thr), không phải PAk đầy đủ; A cần xác nhận lại bằng `pak_density`.

## Kết luận

1. **`k_max` mặc định = 1000, không phải 100.** Với 100, 45–84% số điểm có k̂ bị cắt (trung vị k̂ từ 94 đến 163, tính với d̂ của pipeline), làm sai mật độ, sai số ε và kéo theo kết quả phân cụm. Với 1000, số điểm bị cắt ≤ 0,8% (AGGR), các bộ khác ≤ 0,1%. Bài báo và SI không cho giá trị `k_max` cụ thể.
2. **Chi phí của `k_max = 1000` chấp nhận được:** khoảng 11 s trên SPIR2; đồ thị láng giềng chiếm khoảng 0,6 GB (585 MB) và RAM đỉnh khi tìm láng giềng khoảng 1,9 GB (đo lại ngày 18/12/2026 với `compute_neighbors` hiện tại; bảng ở mục 1 đo cách gọi cũ `kneighbors(X)` với `k_max + 1`), vừa với Colab miễn phí khoảng 12 GB. `compute_neighbors` không cần tính theo khối.
3. **Không bao giờ tạo ma trận khoảng cách N×N** (11 GB, vượt RAM Colab). Áp dụng cho mọi module và baseline.
4. **DPC baseline (#14):** tính δ theo khối 1000 dòng: khoảng 16–26 s, RAM đỉnh khoảng 0,9 GB. Nếu Colab thiếu RAM thì giảm khối xuống 500.
5. **Spectral (#15):** dùng `affinity="nearest_neighbors"` hoặc `"precomputed_nearest_neighbors"` (ma trận sparse), không dùng `"rbf"` (dense N×N).
6. **DPA, bước gán nhãn ngoài `k_max` (B):** với `k_max = 1000` trường hợp này hiếm; khi gặp thì truy vấn bổ sung cho riêng các điểm đó, không dùng ma trận N×N.
7. `DPA()` trên nhánh chính dùng mặc định `k_max=1000` và giới hạn số láng giềng theo `min(k_max, N - 1)` trước khi gọi PAk. Khi gọi trực tiếp `pak_density()` với 5 đến 1.000 mẫu, cần truyền `k_max` trong khoảng `[4, N - 1]`.
