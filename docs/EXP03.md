# Chạy và kiểm tra EXP03

Mở PowerShell tại thư mục gốc của repo rồi chạy các khối lệnh theo thứ tự trong cùng một phiên. Lượt chính cần phiên bản mã chứa merge PR #49 `146c40d0fdf78d8685f1a50609bc5b75638f965b`.

## Cấu hình đã duyệt

| Chế độ | Dữ liệu | Mật độ | Lưới Z | Số dòng |
| --- | --- | --- | --- | ---: |
| S0 (`ci`) | SPIR3 | PAk và kNN với k = 5, 10, 20, 50 | 1, 2, 3 | 15 |
| S1 (`smoke`) | SPIR2 | PAk và kNN với k = 5, 10, 20, 50 | 0,5–4,0, bước 0,1 | 180 |
| Chính (`core`) | CLUS8, SPIR2, AGGR, SPIR3, HORSE | PAk và kNN với k = 5, 10, 20, 50 | 0,5–4,0, bước 0,1 | 900 |
| Bổ sung (`e1`) | Năm bộ như lượt chính | V1 và V2 | 0,5–4,0, bước 0,1 | 360 |

SPIR2 có 38.358 điểm, bốn bộ còn lại có 20.000 điểm mỗi bộ. Mọi cấu hình trong mỗi lượt dùng cùng dữ liệu và thứ tự mẫu, khoảng cách Euclid và TWO-NN. TWO-NN loại các tỷ số có khoảng cách đến láng giềng đầu bằng 0 và bỏ 10% tỷ số lớn nhất trước khi hồi quy qua gốc. $k_{\max}=1000$ cho S1, core và E1, còn S0 dùng $k_{\max}=100$. PAk dùng $D_{\mathrm{thr}}=23.928$. Lượt chính có 5 bộ × 5 cấu hình × 36 giá trị Z. Thuật toán và hình vẽ không dùng lấy mẫu ngẫu nhiên. Manifest ghi seed quy ước 0.

Độ đo gồm NMI_dpa, NMI_halo, FNR_halo, FPR_halo, ACC (Hungarian) và ARI. Tại mỗi bộ và cấu hình, chọn Z nhỏ nhất trong các giá trị có NMI_halo cao nhất sau làm tròn ba chữ số. Giữ nguyên quy tắc halo trong DPA. S0 và S1 khớp lại kNN-20 và đối chiếu mã băm của cả hai mảng nhãn trên toàn bộ lưới tương ứng.

C10 kiểm tra RAM khả dụng trước khi dựng đồ thị và cấp phát ma trận theo số tâm sơ bộ. Riêng bước dựng đồ thị SPIR2 cần ít nhất 2.454.912.000 byte RAM khả dụng, các bước khác có thể cần thêm. Probe và lần khớp qua `DPA.fit` có chi phí riêng. `diagnostics.csv` ghi thời gian khớp mô hình, thời gian quét Z và RSS. RSS đỉnh là giá trị cực đại của cả tiến trình.

## Chuẩn bị môi trường và biên nhận smoke

```powershell
$repo = (Resolve-Path -LiteralPath (git rev-parse --show-toplevel)).Path
Set-Location -LiteralPath $repo
$py = Join-Path $repo '.venv\Scripts\python.exe'
$base = '146c40d0fdf78d8685f1a50609bc5b75638f965b'
git status --short --branch
git merge-base --is-ancestor $base HEAD
if ($LASTEXITCODE -ne 0) { throw 'Thiếu baseline chứa PR #49.' }
git rev-parse HEAD origin/main
& $py --version
& $py -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Kiểm tra thư viện thất bại.' }
& $py -c "import numpy, scipy, sklearn, matplotlib, wandb, psutil, nbconvert, ipykernel, pytest"
if ($LASTEXITCODE -ne 0) { throw 'Thiếu thư viện trong .venv. Cài lại từ requirements.txt rồi kiểm tra lại.' }

$artifactRoot = Join-Path (Split-Path $repo) 'exp03-artifacts'   # phải nằm ngoài repo
$work = Join-Path $artifactRoot ('student-core-' + (Get-Date -Format 'yyyyMMdd-HHmmss-ffff'))
$null = New-Item -ItemType Directory -Path $work
$env:TEMP = $work
$env:TMP = $work
$env:IPYTHONDIR = Join-Path $work 'ipython'
$env:JUPYTER_RUNTIME_DIR = Join-Path $work 'jupyter'
$env:MPLBACKEND = 'Agg'
$env:PYTHONUTF8 = '1'
Remove-Item Env:CI,Env:EXP03_DATASETS,Env:EXP03_CONFIGS,Env:EXP03_OUT_DIR,Env:EXP03_AVAILABLE_RAM_GB,Env:EXP03_C7_RESOLUTION -ErrorAction SilentlyContinue
& $py -c 'from src.data import download_all; download_all()'
if ($LASTEXITCODE -ne 0) { throw 'Không kiểm tra được SHA-256 của toàn bộ dữ liệu.' }
```

Cài thư viện bằng `& $py -m pip install -r requirements.txt` nếu bước kiểm tra báo thiếu. Chạy lại smoke sau khi thay đổi tệp nguồn thuộc khóa cache. Các lệnh xác minh đối chiếu mã băm nguồn, cấu hình và dữ liệu với manifest.

### Dùng biên nhận smoke có sẵn

Biên nhận nằm ngoài repo, trên máy đã chạy smoke. Nhập đường dẫn thư mục chứa `manifest.json` của từng lượt. Nếu chưa có biên nhận, chuyển sang khối tạo mới bên dưới.

~~~powershell
$env:EXP03_S0_DIR = Read-Host 'Thư mục biên nhận S0'
& $py -m scripts.exp03 verify --kind ci --directory $env:EXP03_S0_DIR
if ($LASTEXITCODE -ne 0) { throw 'Biên nhận S0 chưa hợp lệ.' }
$env:EXP03_S1_DIR = Read-Host 'Thư mục biên nhận S1'
& $py -m scripts.exp03 verify --kind smoke --directory $env:EXP03_S1_DIR
if ($LASTEXITCODE -ne 0) { throw 'Biên nhận S1 chưa hợp lệ.' }
~~~

### Chạy lại smoke khi mã nguồn thay đổi

Nếu biên nhận của checkpoint còn khớp khi chạy lệnh verify, dùng trực tiếp biên nhận đó cho lượt chính. Khối dưới đây tạo biên nhận mới khi cần. Các thư mục W&B ở ngoài repo và lượt S1 ghi ở chế độ offline.

~~~powershell
$env:WANDB_CACHE_DIR = Join-Path $work 'wb-cache'
$env:WANDB_DATA_DIR = Join-Path $work 'wb-data'
$env:WANDB_CONSOLE = 'off'
$env:EXP03_RUN_KIND = 'ci'
$env:WANDB_MODE = 'disabled'
& $py -m nbconvert --to notebook --execute notebooks/03_ablation_study.ipynb --output-dir $work --output exp03-s0 --ExecutePreprocessor.timeout=-1
if ($LASTEXITCODE -ne 0) { throw 'S0 thất bại.' }
$env:EXP03_S0_DIR = (Get-ChildItem -LiteralPath $work -Directory -Filter 'exp03-ci-*' |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1).FullName
& $py -m scripts.exp03 verify --kind ci --directory $env:EXP03_S0_DIR
if ($LASTEXITCODE -ne 0) { throw 'Biên nhận S0 chưa hợp lệ.' }

$env:EXP03_RUN_KIND = 'smoke'
$env:WANDB_MODE = 'offline'
$env:EXP03_OUT_DIR = Join-Path $work 'smoke'
& $py -m nbconvert --to notebook --execute notebooks/03_ablation_study.ipynb --output-dir $work --output exp03-s1 --ExecutePreprocessor.timeout=-1
if ($LASTEXITCODE -ne 0) { throw 'S1 thất bại.' }
$env:EXP03_S1_DIR = (Get-ChildItem -LiteralPath $env:EXP03_OUT_DIR -Directory |
    Where-Object { Test-Path -LiteralPath (Join-Path $_.FullName 'manifest.json') } |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1).FullName
& $py -m scripts.exp03 verify --kind smoke --directory $env:EXP03_S1_DIR
if ($LASTEXITCODE -ne 0) { throw 'Biên nhận S1 chưa hợp lệ.' }
~~~

## Lượt chính và dựng lại Notebook 03

Trưởng nhóm đã xác nhận hai cụm và NMI_dpa gần với bài báo sau PR #49. Lệnh dưới đây dùng xác nhận trên Issue #16, gắn với đúng mã run và phiên bản của S1 mới. C1 ở lượt chính còn yêu cầu tái lập chính xác kết quả PAk/SPIR2 của S1. [Xác nhận Issue #16](https://github.com/nnkhlh376/GROUP_13/issues/16#issuecomment-7805397104)

```powershell
$s1 = Get-Content -Raw -Encoding UTF8 -LiteralPath (Join-Path $env:EXP03_S1_DIR 'manifest.json') | ConvertFrom-Json
$s1.checks.C1.preflight | ConvertTo-Json -Depth 6
$approval = @{
    confirmation_url = 'https://github.com/nnkhlh376/GROUP_13/issues/16#issuecomment-7805397104'
    confirmed_by = 'nnkhlh376'
    preflight_run_id = $s1.run_id
    source_commit = $s1.source.commit
}
$env:EXP03_ISSUE16_CONFIRMATION = Join-Path $work 'issue16-confirmation.json'
$approval | ConvertTo-Json | Set-Content -Encoding UTF8 -LiteralPath $env:EXP03_ISSUE16_CONFIRMATION
$env:EXP03_RUN_KIND = 'core'
$env:WANDB_MODE = 'online'
$env:WANDB_CACHE_DIR = Join-Path $work 'wb-cache'
$env:WANDB_DATA_DIR = Join-Path $work 'wb-data'
$env:WANDB_CONSOLE = 'off'
$env:EXP03_STAGING_DIR = Join-Path $work 'staging'
& $py -m wandb login --verify
if ($LASTEXITCODE -ne 0) { throw 'Kiểm tra thông tin đăng nhập W&B.' }
if (Test-Path -LiteralPath 'results/exp03/core') { throw 'Đã có bundle core. Xác minh trước khi chạy lại.' }
$coreLog = Join-Path $work 'core.log'
Write-Output $coreLog
& $py -u -m scripts.exp03 run 2>&1 | Tee-Object -FilePath $coreLog
if ($LASTEXITCODE -ne 0) { throw "Core dừng. Xem $coreLog và thư mục staging." }
```

Script hiện bộ dữ liệu và cấu hình khi bắt đầu khớp. Trong cửa sổ PowerShell thứ hai, chạy `Get-Content -LiteralPath (Read-Host 'Duong dan core.log') -Wait` và nhập đường dẫn vừa được in ở phiên chính. W&B ghi một run cho mỗi cặp bộ dữ liệu và cấu hình, với trục Z, tổng cộng 25 run trong nhóm EXP03.

```powershell
& $py -m scripts.exp03 verify --kind core
if ($LASTEXITCODE -ne 0) { throw 'Bundle core chưa xác minh được.' }
$env:EXP03_RUN_KIND = 'render'
$renderLog = Join-Path $work 'render.log'
& $py -m nbconvert --to notebook --execute notebooks/03_ablation_study.ipynb --output-dir $work --output 03_ablation_study_core_executed --ExecutePreprocessor.timeout=-1 2>&1 | Tee-Object -FilePath $renderLog
if ($LASTEXITCODE -ne 0) { throw "Dựng notebook thất bại. Xem $renderLog." }
```

Thành công khi `verify` in `900 verified rows`. `results/exp03/core/` chứa `manifest.json`, `checks.json`, `sweep.csv`, `diagnostics.csv`, `distributions.npz`, `summary.md` (T1–T4) và sáu hình PNG (F1–F6). `render` dựng lại bảng và hình trong thư mục tạm từ bundle đã xác minh và lưu notebook đã thực thi vào `$work`.

### Xuất bản xem học thuật

Xuất HTML từ notebook đã thực thi. Bản HTML hiển thị nội dung học thuật, bảng và hình. Notebook thực thi và bundle vẫn lưu bằng chứng xác minh.

~~~powershell
$renderedNotebook = Join-Path $work '03_ablation_study_core_executed.ipynb'
& $py -m nbconvert --to html --no-input --TagRemovePreprocessor.enabled=True --TagRemovePreprocessor.remove_cell_tags=exp03-provenance $renderedNotebook --output-dir $work
if ($LASTEXITCODE -ne 0) { throw 'Không xuất được bản xem học thuật.' }
~~~

## Khôi phục khi chạy dừng

Trong `core.log`, tìm dòng `Evidence:` để lấy thư mục lượt bị dừng. Đọc `manifest.json`, `checks.json` và `diagnostics.csv`. Với C10, giải phóng RAM hoặc chuyển sang máy đủ RAM rồi chạy lại. `EXP03_AVAILABLE_RAM_GB` chỉ có thể hạ ngưỡng RAM đo được để thử nghiệm.

C7 so sánh kNN-20 với CSV EXP01 lịch sử. Với trạng thái `REVIEW`, kiểm tra chênh lệch theo bộ, Z và độ đo cùng nguồn gốc hai lượt. Giữ nguyên CSV lịch sử. Quyết định của nhóm cần gắn với `comparison_sha256` trong `checks.json`.

S1 sau PR #49 đã ghi nhận chênh lệch ở các độ đo halo của kNN-20 trên SPIR2. Lượt chính dự kiến dừng ở C7 sau khi tính xong 900 dòng và lưu bằng chứng. Khi nhóm duyệt bằng văn bản, chạy khối dưới đây với đường dẫn staging ghi trong log. Lệnh dùng lại bảng quét, mảng chẩn đoán và các mã run W&B của lượt đó.

~~~powershell
$staged = Read-Host 'Duong dan thu muc Evidence cua core'
$checks = Get-Content -Raw -Encoding UTF8 -LiteralPath (Join-Path $staged 'checks.json') | ConvertFrom-Json
if ($checks.C7.status -ne 'REVIEW') { throw 'Lượt này cần xử lý theo nguyên nhân trong checks.json.' }
$checks.C7.historical | ConvertTo-Json -Depth 8
$resolution = @{
    comparison_sha256 = $checks.C7.comparison_sha256
    reviewer = (Read-Host 'Nguoi da duyet ket qua doi chieu C7')
    analysis = (Read-Host 'Ket luan doi chieu ma nhom da duyet')
    url = (Read-Host 'Lien ket HTTPS toi xac nhan bang van ban')
}
$resolutionFile = Join-Path $work 'c7-resolution.json'
$resolution | ConvertTo-Json | Set-Content -Encoding UTF8 -LiteralPath $resolutionFile
& $py -m scripts.exp03_recover --directory $staged --resolution $resolutionFile
if ($LASTEXITCODE -ne 0) { throw 'Bằng chứng staging hoặc xác nhận C7 chưa hợp lệ.' }
& $py -m scripts.exp03 verify --kind core
~~~

Sau khi verify báo 900 dòng, tiếp tục khối dựng Notebook 03 ở chế độ `render`.

## Tùy chọn · Lượt bổ sung E1

Chạy sau khi xác minh core. V1 dùng công thức kNN với số láng giềng thích nghi do PAk chọn. V2 giữ log mật độ PAk và dùng sai số kNN giả định. E1 tạo 360 dòng và T5 ở `results/exp03/e1/`.

```powershell
$env:EXP03_RUN_KIND = 'e1'
$env:WANDB_MODE = 'online'
$e1Log = Join-Path $work 'e1.log'
& $py -m nbconvert --to notebook --execute notebooks/03_ablation_study.ipynb --output-dir $work --output 03_ablation_study_e1_executed --ExecutePreprocessor.timeout=-1 2>&1 | Tee-Object -FilePath $e1Log
if ($LASTEXITCODE -ne 0) { throw "E1 dừng. Xem $e1Log và thư mục staging." }
& $py -m scripts.exp03 attach-e1-notebook --notebook (Join-Path $work '03_ablation_study_e1_executed.ipynb')
if ($LASTEXITCODE -ne 0) { throw 'Không gắn được notebook đã thực thi vào bundle E1.' }
& $py -m scripts.exp03 verify --kind e1
```

## Kiểm tra Colab sau khi có phiên bản trên GitHub

Mở notebook đúng commit trên Colab. Khi kiểm tra lượt tính mới, thêm ô tạm trước ô thiết lập và thay `REVISION` bằng commit SHA đầy đủ mà Colab đang mở.

```python
%env EXP03_COLAB_BRANCH=feat/19-exp03-ablation
%env EXP03_COLAB_REVISION=REVISION
%env EXP03_RUN_KIND=colab-smoke
%env EXP03_DATASETS=SPIR2
%env WANDB_MODE=offline
```

Dùng **Run all** trong phiên Colab mới. Notebook xác minh commit của bản clone trước khi cài thư viện. Sau khi xuất hiện 180 dòng đã xác minh, tải `manifest.json` và `sweep.csv` từ `run_dir` để lưu bằng chứng Colab. Kiểm tra chế độ `render` trong một phiên mới tại commit chứa bundle core đã xác minh và ghi URL Colab sau khi hoàn tất.

## Bàn giao kết quả

Gửi đường dẫn `$work`, `core.log`, notebook đã thực thi và thư mục `results/exp03/core/`. Nếu C7 dừng lượt chạy, gửi đường dẫn thư mục staging có `manifest.json` và `checks.json` cùng log. Lượt S1 lịch sử `20261216T162003844789Z-d450427-smoke` thuộc mã trước PR #49 và lưu riêng để truy vết Issue #21. [Issue #21](https://github.com/nnkhlh376/GROUP_13/issues/21)
