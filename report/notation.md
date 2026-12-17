# Bảng ký hiệu và tóm tắt Methods (bản nháp, issue #5)

Nguồn: `paper/paper.pdf` (arXiv:1802.10549v2), mục 2.1.1–2.1.6; `paper/SI.pdf`, Text S1–S2.
Cột "Tên trong code" khớp với bản nháp interface trong `src/` (issue #3).

## 1. Bảng ký hiệu

### Dữ liệu và láng giềng

| Ký hiệu | Ý nghĩa | Công thức / nguồn | Tên trong code |
| --- | --- | --- | --- |
| $N$ | Số điểm dữ liệu | | `n_samples` |
| $D$ | Số chiều của không gian đặc trưng (chiều ngoài) | | `n_features` |
| $x_i$ | Điểm thứ $i$ | | `X[i]` |
| $r_{ij}$ | Khoảng cách giữa $i$ và $j$ | Euclid (MNIST trong bài dùng tangent distance) | |
| $r_{i,l}$ | Khoảng cách từ $i$ tới láng giềng gần thứ $l$; $r_{i,0}=0$ | Mục 2.1.1 | `neighbors.distances[i, l-1]` |
| $k_{\max}$ | Số láng giềng tối đa được xét | SI, Text S1.2 | `k_max` |

### Số chiều nội tại (TWO-NN)

| Ký hiệu | Ý nghĩa | Công thức / nguồn | Tên trong code |
| --- | --- | --- | --- |
| $d$ | Số chiều nội tại (ID) của đa tạp chứa dữ liệu | Ước lượng bằng TWO-NN [12] | `intrinsic_dim` |
| $\mu_i$ | Tỉ số khoảng cách láng giềng thứ 2 và thứ 1 | $\mu_i = r_{i,2}/r_{i,1}$ (Facco et al., 2017) | |
| $F(\mu)$ | Hàm phân phối của $\mu$ | $F(\mu)=1-\mu^{-d}$, nên $-\log(1-F(\mu)) = d\log\mu$; hồi quy tuyến tính qua gốc toạ độ, bỏ 10% $\mu$ lớn nhất | |

Bài DPA không trình bày TWO-NN, chỉ trích dẫn [12]. Dòng $\mu_i$, $F(\mu)$ lấy từ bài TWO-NN gốc, cần đối chiếu khi đọc [12].

### Ước lượng mật độ PAk (mục 2.1.1, SI Text S1)

| Ký hiệu | Ý nghĩa | Công thức / nguồn | Tên trong code |
| --- | --- | --- | --- |
| $\omega_d$ | Thể tích hình cầu đơn vị trong $d$ chiều | $\omega_d = \pi^{d/2}/\Gamma(d/2+1)$ | |
| $V_{i,k}$ | Thể tích hình cầu chứa $k$ láng giềng của $i$ | $V_{i,k}=\omega_d\, r_{i,k}^d$ | |
| $v_{i,l}$ | Thể tích vỏ cầu giữa láng giềng $l-1$ và $l$ | $v_{i,l}=\omega_d\,(r_{i,l}^d - r_{i,l-1}^d)$; $\sum_{l\le k} v_{i,l}=V_{i,k}$ | |
| $\rho_i$ | Mật độ điểm chưa chuẩn hoá tại $i$ | Số điểm kỳ vọng trên một đơn vị thể tích $d$ chiều | |
| $F_i$ | "Năng lượng tự do" tại $i$ | $F_i = -\log\rho_i$ | |
| $\mathcal{L}_{i,k}(\rho_i)$ | Log-likelihood khi mật độ không đổi trong $k$ láng giềng | (1): $k\log\rho_i - \rho_i V_{i,k}$; cực đại cho $\rho_i = k/V_{i,k}$ (kNN thường) | |
| $D_k$ | Hai lần hiệu log-likelihood giữa mô hình mật độ riêng và mật độ chung tại $i$ và $j$ | $j$ là láng giềng thứ $k$ của $i$. So sánh $V_{i,k-1}$ với $V_{j,k-1}$ | |
| $D_{thr}$ | Ngưỡng của kiểm định likelihood ratio | $23{,}928$, ứng với p-value $10^{-6}$ | `D_thr` |
| $\hat k_i$ | Số láng giềng dùng để ước lượng mật độ tại $i$ | Thử $k=4,\ldots,K$. Lần bác bỏ đầu tiên ($D_k\ge D_{thr}$) cho $\hat k_i=k-1$. Nếu mọi lần đều chấp nhận thì $\hat k_i=K$ | `k_hat` |
| $a$ | Tham số độ dốc: hiệu chỉnh tuyến tính của $\log\rho$ theo thứ tự láng giềng | $\rho_{\text{eff}} = e^{-F_i + a\,l}$; (S1) | |
| $\log\rho_i$ | Log mật độ PAk tại hạng $l=0$ | Rút $F_i$ khỏi (S1), rồi tìm $a$ bằng Newton có bảo vệ trên score tách hai phía của hạng trung tâm | `log_rho` |
| $\varepsilon_i$ | Độ lệch chuẩn (sai số) của $\log\rho_i$ | $\varepsilon_i=\sqrt{\dfrac{4\hat k_i+2}{(\hat k_i-1)\,\hat k_i}}$ (từ ma trận Fisher) | `log_rho_err` |
| $NN_i$ | Lân cận tối ưu của $i$ | Bài báo dùng $r_{ij} < r_{i,\hat k_i}$. DPA trên nhánh chính lấy $\hat k_i$ láng giềng đầu tiên, gồm cả hạng $\hat k_i$. | `neighbors.indices[i, :k_hat[i]]` |

PAk tính thể tích vỏ trong không gian log. Hai bán kính lưu trữ bằng nhau cho vỏ có thể tích bằng 0. Mặc định của `pak_density()` là `k_max=1000` và `D_thr=23.928`. Hàm báo `ValueError` khi `N <= k_max`. Với `5 <= N <= 1000`, truyền `k_max=min(1000, N - 1)` tường minh. Thực nghiệm của đồ án truyền `k_max=1000` tường minh.

### Ước lượng mật độ kNN với $k$ cố định (EXP03)

Hàm `knn_density` dùng $r_{i,k}$ ở cột `k - 1` của `neighbors.distances`, với điểm đang xét đã được loại khỏi danh sách láng giềng. Cực đại của (1) cho $\rho_i = k / V_{i,k}$. Tính trực tiếp $\log\rho_i = \log k - \log\omega_d - d\log r_{i,k}$, với $\log\omega_d = (d/2)\log\pi - \log\Gamma(d/2+1)$.

`DensityResult` lưu `k_hat[i] = k` và sai số chuẩn xấp xỉ `log_rho_err[i] = 1 / sqrt(k)` cho mọi điểm. Nếu không truyền $d$, hàm dùng TWO-NN nên đồ thị cần có ít nhất hai cột, kể cả khi $k=1$. Điểm trùng tọa độ được giữ trong đồ thị. Bán kính $r_{i,k}=0$ làm thể tích bằng 0 và hàm báo `ValueError`.

Khi truyền `neighbors`, đồ thị phải được tính trên cùng dữ liệu `X`, cùng thứ tự mẫu và theo độ đo khoảng cách muốn dùng. Mỗi hàng chỉ chứa các chỉ số láng giềng phân biệt, kể cả khi các điểm có cùng tọa độ hoặc cùng khoảng cách.

### Tìm đỉnh mật độ (mục 2.1.2)

| Ký hiệu | Ý nghĩa | Công thức / nguồn | Tên trong code |
| --- | --- | --- | --- |
| $g_i$ | Log mật độ đã trừ sai số; dùng thay $\rho$ để chọn tâm | (3): $g_i=\log\rho_i-\varepsilon_i$ | `g` |
| $\delta_i$ | Khoảng cách tới điểm gần nhất có $g$ lớn hơn | $\delta_i=\min_{j:\,g_j>g_i} r_{ij}$ | `delta` |
| Heuristic 1 | $i$ là tâm nếu (1) $\delta_i > r_{i,\hat k_i}$ và (2) $i\notin NN_j$ với mọi $j$ có $g_j>g_i$ | Algorithm 1 | `find_centers` |
| $c$ | Nhãn cụm; mỗi điểm không phải tâm được gán vào cụm của điểm gần nhất có $g$ lớn hơn, xét theo thứ tự $g$ giảm dần | | `labels` |

### Điểm biên và điểm yên ngựa (mục 2.1.3)

| Ký hiệu | Ý nghĩa | Công thức / nguồn | Tên trong code |
| --- | --- | --- | --- |
| Heuristic 2 | $i\in c$ là điểm biên giữa $c$ và $c'$ nếu $j=\arg\min_{k\in c'} r_{ik}$ thoả $r_{ij}<r_{i,\hat k_i}$, và $i=\arg\min_{k\in c} r_{jk}$ | Algorithm 2 | `find_saddles` |
| $\text{Border}_{cc'}$ | Tập điểm biên giữa $c$ và $c'$ | | |
| $\log\rho_{cc'}$, $\varepsilon_{cc'}$ | Log mật độ và sai số tại điểm yên ngựa: điểm biên có $g$ lớn nhất | | `saddle_log_rho`, `saddle_err` |

### Gộp cụm và halo (mục 2.1.4)

| Ký hiệu | Ý nghĩa | Công thức / nguồn | Tên trong code |
| --- | --- | --- | --- |
| $\log\rho_c$, $\varepsilon_c$ | Log mật độ và sai số tại tâm cụm $c$ | | `center_log_rho`, `center_err` |
| $Z$ | Mức tin cậy thống kê; **tham số tự do duy nhất** của DPA | | `Z` |
| Heuristic 3 | Gộp $c$ vào $c'$ nếu $\log\rho_c-\log\rho_{cc'} < Z\,(\varepsilon_c+\varepsilon_{cc'})$; xét các cặp theo $\log\rho_{cc'}$ giảm dần, lặp tới khi không gộp được nữa | Algorithm 3 | `merge_clusters` |
| $\tilde Z_c$ | Mức ý nghĩa của đỉnh $c$ | $\tilde Z = \dfrac{F_c - F_{cc'}}{\varepsilon_c+\varepsilon_{cc'}}$ (SI, Text S2) | |
| halo | Điểm có mật độ thấp hơn mật độ biên của cụm nó thuộc về; gán nhãn kém tin cậy | Xem mục 3, điểm (5) | `halo` |

### Topography (mục 2.1.5)

| Ký hiệu | Ý nghĩa | Công thức / nguồn | Tên trong code |
| --- | --- | --- | --- |
| $N_{clus}$ | Số cụm sau khi gộp | | `n_clusters` |
| Ma trận topography | Ma trận $N_{clus}\times N_{clus}$ đối xứng: đường chéo là $\log\rho_c$ của đỉnh, ngoài chéo là $\log\rho_{cc'}$ của yên ngựa, bằng 0 nếu hai cụm không tiếp xúc | Mục 1, Algorithm 3 | `topography` |
| $d_{cc'}$ | Khoảng cách giữa 2 cụm để dựng dendrogram (single linkage) | $d_{cc'}=\max_i\log\rho_i-\log\rho_{cc'}$ | |

### Đánh giá (mục 3.1)

| Ký hiệu | Ý nghĩa |
| --- | --- |
| NMI$_{dpa}$ | NMI khi không gán halo, bỏ các điểm nhiễu (nhãn thật $-1$) |
| NMI$_{halo}$ | NMI trên mọi điểm, halo và nhiễu là cùng một nhãn |
| FNR$_{halo}$, FPR$_{halo}$ | Tỉ lệ âm tính giả và dương tính giả khi coi halo là dự đoán nhiễu |
| $[Z_{best}]$ | Khoảng $Z$ cho NMI$_{halo}$ lớn nhất |
| $[Z_{90\%}]$ | Khoảng $Z$ mà NMI$_{halo}$ đạt ít nhất 90% giá trị lớn nhất |

## 2. Tóm tắt pipeline

```
X ──► kNN (k_max) ──► TWO-NN: d ──► PAk: log ρ_i, ε_i, k̂_i      (2.1.1)
                                        │
                                        ▼
                         g_i = log ρ_i − ε_i, δ_i
                                        │
                     Heuristic 1: tâm cụm, gán nhãn sơ bộ        (2.1.2)
                                        │
                     Heuristic 2: điểm biên, yên ngựa ρ_cc'      (2.1.3)
                                        │   ← mọi thứ ở trên không phụ thuộc Z, tính một lần
                     Heuristic 3 (Z): gộp cụm, halo              (2.1.4, 2.1.6)
                                        │
                     Topography: ma trận, dendrogram, network    (2.1.5)
```

1. **2.1.1 PAk.** Nếu mật độ quanh $i$ không đổi thì các thể tích vỏ cầu $v_{i,l}$ độc lập và theo phân phối mũ với tham số $\rho$. Từ đó suy ra likelihood (1). $k$ càng lớn thì phương sai càng nhỏ, nhưng mật độ dễ không còn đồng đều (bias). PAk chọn $\hat k_i$ lớn nhất mà kiểm định likelihood ratio chưa bác bỏ giả thuyết "mật độ không đổi" ($D_{thr}=23{,}928$), rồi hiệu chỉnh bằng tham số độ dốc $a$ và trả về $\log\rho_i$ cùng sai số $\varepsilon_i$. Thể tích đo trong đa tạp $d$ chiều, không đo trong không gian $D$ chiều.
2. **2.1.2 Tìm đỉnh.** Dùng $g_i=\log\rho_i-\varepsilon_i$ để điểm có sai số lớn khó thành tâm. Heuristic 1 tự chọn tâm, không cần nhìn decision graph như DPC. Kết quả thường chia quá nhiều cụm (Hình S1), vì cả dao động thống kê cũng thành đỉnh.
3. **2.1.3 Yên ngựa.** Heuristic 2 tìm các cặp điểm "đối diện nhau" ở hai cụm. Yên ngựa giữa $c$ và $c'$ là điểm biên có $g$ lớn nhất.
4. **2.1.4 Gộp và halo.** Đỉnh nào không cao hơn yên ngựa một cách có ý nghĩa (với $Z$ lần sai số) thì bị gộp. Đây chính là một phép kiểm định đa đỉnh (multimodality test). Những điểm có mật độ thấp hơn mật độ biên bị gán là halo.
5. **2.1.5 Topography.** Biểu diễn bằng dendrogram (single linkage theo $d_{cc'}$; chiều cao nhánh tỉ lệ mật độ đỉnh, bề ngang tỉ lệ số điểm) và bằng đồ thị mạng (độ dày cạnh tỉ lệ $\log\rho_{cc'}$, diện tích nút tỉ lệ số điểm).
6. **2.1.6 Chọn Z.** $Z$ nhỏ thì nhạy nhưng dễ ra cụm giả; $Z$ lớn thì tin cậy hơn nhưng có thể bỏ sót. Theo SI Text S2, giá trị $Z$ phù hợp chủ yếu phụ thuộc vào $d$; ví dụ với $Z=1{,}5$ thì loại được khoảng 96% đỉnh giả khi $k=10, d=2$.

## 3. Chỗ chưa rõ hoặc mâu thuẫn trong bài (cần chốt)

1. **Công thức $D_k$** (SI Text S1.2). Đặt $t=d(\log r_{i,k-1}-\log r_{j,k-1})$ với $j$ là láng giềng thứ $k$. Dạng tính ổn định là $D_k=4(k-1)\log\cosh(t/2)$.
2. **Điểm dừng của kiểm định.** SI dùng $\hat k_i=k-2$ sau khi đã tăng biến $k$ thêm một lần. Thuật toán trả về hạng bác bỏ trừ một và xét cả $k=K$.
3. **Dấu của $F_i$.** Theo (S1), $F_i=-\log\rho_i$. Tại $a=0$, $F_i=\log(V_{i,\hat k_i}/\hat k_i)$.
4. **Thể tích và bước Newton trong SI.** Công thức vỏ cầu dùng $v_{i,k}=V_{i,k}-V_{i,k-1}$. Bộ giải giảm còn một tham số $a$ và dùng chia đôi khi bước Newton ra ngoài khoảng kẹp.
5. **Điều kiện halo.** Text 2.1.4 viết: halo nếu mật độ *thấp hơn mật độ biên **cao nhất*** giữa cụm của nó và các cụm khác, tức $\rho_i<\max_{c'}\rho_{cc'}$. Algorithm 3 lại viết $\rho_i<\min\{\rho_{cc'}\}$. Hai cách cho kết quả khác nhau; nên đối chiếu với DADApy để chọn và ghi vào phần sai lệch.
6. **Ô "không tiếp xúc" của ma trận topography** được đặt bằng 0, nhưng $\log\rho$ có thể âm. Trong code nên dùng `nan` hoặc `-inf` cho ô này.
7. **Gán nhãn theo "điểm gần nhất có $g$ lớn hơn"** đòi hỏi tìm ngoài danh sách $k_{\max}$ láng giềng với các điểm ở xa. Cần cách tính hiệu quả trên 20.000–38.358 điểm (liên quan issue #4).
8. **Algorithm 1, dòng 14** viết $j\in NN_i$, còn Heuristic 1 viết $i\notin NN_j$. Code làm theo Heuristic 1: nếu theo pseudocode thì điều kiện (2) trùng với điều kiện (1).
9. **$NN_j$ có gồm láng giềng thứ $\hat k_j$ không.** Main text định nghĩa bằng $r<r_{\hat k_j}$ (không gồm), pseudocode lặp $1..\hat k_j$ (gồm). Code theo interface: gồm.
10. **Algorithm 2, dòng 9** thêm `candidate` (điểm $j\in c'$) vào $Border_{cc'}$, còn Heuristic 2 gọi $i\in c$ là điểm biên. Code theo Heuristic 2: thêm $i$.
11. **Điều kiện (2) của Heuristic 2.** Text lấy $i=\arg\min_{k\in c} r_{jk}$ trên cả cụm $c$; pseudocode chỉ xét $\hat k_j$ láng giềng của $j$. Code theo pseudocode (Algorithm 2, dòng 7): chỉ xét $\hat k_j$ láng giềng của $j$; nếu $i$ không nằm trong đó thì không phải điểm biên. Bản trước xét cả $k_{\max}$ láng giềng của $j$, làm SPIR2 có $\mathrm{NMI}_{dpa}=0{,}908$ thay vì $0{,}966$ như bài; CLUS8, AGGR, SPIR3, HORSE không đổi.
12. **Chốt cho mục 5 và Heuristic 3.** Halo dùng yên ngựa **cao nhất** (theo text 2.1.4). Đã đối chiếu DADApy (commit `947c05da`, `dadapy/clustering.py`): ngưỡng halo của cụm $j$ là `max(log_den_bord_m[j])`, tức cũng là yên ngựa cao nhất; Algorithm 3 ghi min là chỗ lệch của pseudocode, ghi vào phần sai lệch của báo cáo. Một cặp được gộp khi điều kiện của Heuristic 3 đúng với một trong hai đỉnh; trong các cặp gộp được, gộp cặp có yên ngựa cao nhất trước.
