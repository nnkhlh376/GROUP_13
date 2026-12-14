# PAk validation against DADApy 0.4.0

The project uses Python 3.11. The reference uses an isolated Python 3.12 environment and the source archive pinned in V1.3 Final. Run the following PowerShell blocks from the repository root.

## Environment setup

~~~powershell
Set-Location 'C:\HCMUS\Data Mining\Final\GROUP_13'
$Research = (Resolve-Path '..\DPA_Research').Path
$External = Join-Path $Research 'artifacts'
$Project = (Join-Path (Get-Location) '.venv\Scripts\python.exe')
$RefDir = Join-Path $External 'ref_env\dadapy040'
$Ref = Join-Path $RefDir 'Scripts\python.exe'
$Packages = Join-Path $External 'ref_pkgs'

function Invoke-PAkPython {
    param([string]$Executable, [Parameter(ValueFromRemainingArguments)] [string[]]$Arguments)
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) { throw "Exit $LASTEXITCODE from $Executable" }
}

# For a fresh project checkout with Python 3.11 installed:
# py -3.11 -m venv .venv
# Invoke-PAkPython $Project -m pip install -r requirements.txt
~~~

The Windows reference build uses Microsoft C++ Build Tools. If the reference environment already exists, verify it with the last command in this block. For a fresh build, use the Windows Python launcher or the commented uv commands for an isolated runtime.

~~~powershell
New-Item -ItemType Directory -Force -Path $Packages | Out-Null
py -3.12 -m venv $RefDir
# If the launcher has no Python 3.12, create the environment using uv:
# $env:UV_PYTHON_INSTALL_DIR = Join-Path $External 'python'
# $env:UV_CACHE_DIR = Join-Path $External 'uv-cache'
# uv python install 3.12.16
# & (Join-Path $env:UV_PYTHON_INSTALL_DIR 'cpython-3.12.16-windows-x86_64-none\python.exe') -m venv $RefDir

Invoke-PAkPython $Ref -m pip install 'numpy==2.2.6' 'scipy==1.15.3' 'scikit-learn==1.6.1' 'matplotlib==3.10.3' 'tqdm==4.67.1' 'networkx==3.4.2' 'joblib==1.5.1' 'setuptools==80.9.0' 'wheel==0.45.1'
Invoke-PAkPython $Ref -m pip download 'dadapy==0.4.0' --no-deps --no-binary ':all:' --no-build-isolation -d $Packages
$Sdist = Join-Path $Packages 'dadapy-0.4.0.tar.gz'
if ((Get-FileHash $Sdist -Algorithm SHA256).Hash -ne '437d7ae424f1569bbb3e8bb6570871a87e84616987a0ea7c42e0aaed4a93790b') {
    throw 'DADApy source archive checksum mismatch'
}
Invoke-PAkPython $Ref -m pip install --no-deps --no-build-isolation $Sdist
Invoke-PAkPython $Ref -c 'from dadapy import Data; import sys; print(sys.version)'
~~~

### WSL2 fallback

Use WSL2 Ubuntu with Python 3.12, its venv support, and a C compiler. Keep the other stages in the project environment. The same Bash commands work in a Colab terminal with Python 3.12 by setting the paths to its mounted project and research workspace.

~~~bash
cd '/mnt/c/HCMUS/Data Mining/Final/GROUP_13'
external='../DPA_Research/artifacts'
refdir="$external/ref_env/dadapy040-wsl"
packages="$external/ref_pkgs"
mkdir -p "$packages"
python3.12 -m venv "$refdir"
ref="$refdir/bin/python"
"$ref" -m pip install numpy==2.2.6 scipy==1.15.3 scikit-learn==1.6.1 matplotlib==3.10.3 tqdm==4.67.1 networkx==3.4.2 joblib==1.5.1 setuptools==80.9.0 wheel==0.45.1
"$ref" -m pip download dadapy==0.4.0 --no-deps --no-binary :all: --no-build-isolation -d "$packages"
sdist="$packages/dadapy-0.4.0.tar.gz"
printf '%s  %s\n' 437d7ae424f1569bbb3e8bb6570871a87e84616987a0ea7c42e0aaed4a93790b "$sdist" | sha256sum -c - &&
  "$ref" -m pip install --no-deps --no-build-isolation "$sdist"
# At the reference stage, match the run name and K from the project commands.
run=SPIR2_K1000
k=1000
"$ref" validation/pak_dadapy/run_reference.py --artifacts "$external/pak_validation/$run" --evidence "results/pak_validation/$run" --k-max "$k"
~~~

## Tests and synthetic smoke

The supplied evidence uses `SMOKE_gauss2d_K200`. Use a fresh directory pair for another run. The full test suite downloads the checksummed fixtures used by the existing data-loader tests.

~~~powershell
Invoke-PAkPython $Project -m pytest tests/test_pak_density.py -q
Invoke-PAkPython $Project -m pytest tests/test_density.py -q
Invoke-PAkPython $Project -m pytest -q -p no:cacheprovider --basetemp (Join-Path $External ("pytest-" + [guid]::NewGuid()))
Invoke-PAkPython $Project -c 'import numpy as np; from src.density import pak_density; X=np.random.default_rng(0).standard_normal((2000,2)); r=pak_density(X,intrinsic_dim=2.0,k_max=200); assert np.isfinite(r.log_rho).all(); print(r.k_hat.min(),r.k_hat.max())'

$Run = 'SMOKE_gauss2d_K200_local'
$Art = Join-Path $External "pak_validation\$Run"
$Evd = "results\pak_validation\$Run"
Invoke-PAkPython $Project -m validation.pak_dadapy.freeze_criteria --mode smoke --evidence $Evd
Invoke-PAkPython $Project -m validation.pak_dadapy.prepare_graph --synthetic gaussian2d --n 2000 --seed 12345 --k-max 200 --artifacts $Art --evidence $Evd
Invoke-PAkPython $Project -m validation.pak_dadapy.run_ours --artifacts $Art --evidence $Evd --k-max 200 --dthr chi2
Invoke-PAkPython $Ref validation/pak_dadapy/run_reference.py --artifacts $Art --evidence $Evd --k-max 200
Invoke-PAkPython $Project -m validation.pak_dadapy.compare --artifacts $Art --evidence $Evd
~~~

## Full SPIR2 validation

Run this block after the synthetic smoke and use the frozen criteria for retries. The primary run uses the exact chi-square quantile. The secondary project run measures changes under the public default threshold. The cached dataset, shared graph, estimator outputs, and full per-point evidence live under the research workspace.

~~~powershell
$Run = 'SPIR2_K1000'
$Art = Join-Path $External "pak_validation\$Run"
$Evd = "results\pak_validation\$Run"
$Data = Join-Path $External 'data'
Invoke-PAkPython $Project -m validation.pak_dadapy.freeze_criteria --mode full --evidence $Evd
Invoke-PAkPython $Project -m validation.pak_dadapy.prepare_graph --dataset SPIR2 --k-max 1000 --data-dir $Data --artifacts $Art --evidence $Evd
Invoke-PAkPython $Project -m validation.pak_dadapy.run_ours --artifacts $Art --evidence $Evd --data-dir $Data --k-max 1000 --dthr chi2
Invoke-PAkPython $Project -m validation.pak_dadapy.run_ours --artifacts $Art --evidence $Evd --data-dir $Data --k-max 1000 --dthr 23.928 --tag default_thr
Invoke-PAkPython $Ref validation/pak_dadapy/run_reference.py --artifacts $Art --evidence $Evd --k-max 1000
Invoke-PAkPython $Project -m validation.pak_dadapy.compare --artifacts $Art --evidence $Evd --data-dir $Data
~~~

## Verify and view the result

The comparison reconstructs the split-score tolerance and scaled gradient independently for every point. It records every unequal neighborhood and the 20 largest aligned density differences. Use `--verify-only` to verify the published hashes without rerunning either estimator. For an independent numerical review, rerun the comparison against a copy of the saved artifacts and evidence.

The saved runs passed `k_max` explicitly (200 for smoke and 1000 for SPIR2). The source hashes in their metadata identify the checkout used to generate the evidence. To generate new estimator outputs after a source change, use fresh artifact and evidence directories. `run_ours` requires the current source hashes to match those recorded when the shared graph was built.

~~~powershell
Invoke-PAkPython $Project -m validation.pak_dadapy.compare --artifacts $Art --evidence $Evd --verify-only
$Summary = Get-Content "$Evd\summary.json" -Raw | ConvertFrom-Json
$Summary | Select-Object outcome, review_resolution, k_hat_agreement, diagnostic_flags
$Summary.criteria_status
Import-Csv "$Evd\unequal_khat_and_outliers.csv" | Where-Object khat_equal -eq 'False'
~~~

The comparison exits nonzero for `FAIL`. `REVIEW_REQUIRED` writes the open flags and exits successfully so the evidence can be verified. To attach an investigation, pass `--investigations <review.json>` to `compare`. The JSON may contain `unequal_khat` keyed by zero-based point index with `status` and `explanation`, `ours_caused` keyed by tolerance ID with the cause, or `diagnostic_flags` with additional observed structure. Student acceptance is recorded using `review` with `resolution` set to `accepted_by_student` and the student's `reviewer` and `explanation`. Issue #10 requires the full SPIR2 comparison and independent review of its saved evidence.
