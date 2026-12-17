"""Controlled EXP03 execution, validation and publication for the ablation notebook."""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
import csv
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import gc
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tempfile
from time import perf_counter
from urllib.parse import urlparse
from uuid import uuid4

import numpy as np
import psutil
from scipy.special import gammaln
from scipy.stats import spearmanr

from src.clustering import find_centers, merge_clusters, preliminary_clustering
from src.data import BASE_URL, DADAPY_COMMIT, SYNTHETIC_DATASETS, load_dataset
from src.density import D_THR_DEFAULT, DensityResult, compute_neighbors, knn_density, pak_density
from src.intrinsic_dimension import twonn
from src.metrics import evaluate_dpa, signed_deviation
from src.model import DPA

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = "notebooks/03_ablation_study.ipynb"
SCHEMA = 1
PAK_HEAD = "28a6d16c020835ab8440612dd6061f98dbd3837d"
PAK_MERGE = "41398d7437224ceefe72a711c71f5a1704509c25"
MODEL_MERGE = "2d4b6f925fc94a9dcdc734444ceb76dca1da5c34"
HISTORICAL = "results/table1_sweep_knn.csv"
HISTORICAL_COMMIT = "26d9512"
METRIC = "euclidean"
Z_GRID = tuple(i / 10 for i in range(5, 41))
K_MAX = 1000
FIXED = {"knn5": 5, "knn10": 10, "knn20": 20, "knn50": 50}
CORE = ("pak", *FIXED)
E1 = ("pak_adaptive_knn", "pak_logrho_eps_knn")
MODES = {"ci": "disabled", "smoke": "offline", "colab-smoke": "offline",
         "core": "online", "e1": "online"}
WANDB = dict(project="GROUP_13", entity="nklinh2410-i-h-c-qu-c-gia-tp-hcm", group="EXP03")
BOUNDS = {"NMI_dpa": 0, "NMI_halo": 0, "FNR_halo": 0, "FPR_halo": 0, "ACC": 0, "ARI": -0.5}
TOL = 1e-12
PAPER_Z = {"CLUS8": (1.5, 1.9), "SPIR2": (2.9, 4.0), "AGGR": (2.0, 2.5),
           "SPIR3": (2.5, 3.6), "HORSE": (2.6, 4.0)}
SOURCE_FILES = (
    "src/data.py", "src/density.py", "src/intrinsic_dimension.py", "src/clustering.py",
    "src/model.py", "src/metrics.py", "requirements.txt", "scripts/exp03.py",
    "scripts/exp03_report.py",
)
CHECKS = tuple(f"C{i}" for i in range(1, 13))
SWEEP_FIELDS = (
    "run_id", "dataset", "config", "density", "k", "k_max", "Z", "step", "n_clusters",
    *BOUNDS, "T_eff", "fit_seconds", "intrinsic_dim", "labels_sha256", "labels_halo_sha256",
)
DIAG_FIELDS = """
dataset config N X_sha256 y_sha256 graph_indices_sha256 graph_distances_sha256 d_hex
log_rho_sha256 k_hat_sha256 log_rho_err_sha256 probe_C n_prelim n_contact_pairs
mem_required_bytes mem_available_bytes fit_stage_available_bytes graph_probe_available_bytes
graph_probe_peak_rss_mb khat_min khat_q25 khat_median khat_q75 khat_max
khat_censored_frac eps_q25 eps_median eps_q75 zcrit_q10 zcrit_median zcrit_q90
zcrit_frac_below_0.5 zcrit_frac_above_4 spearman_logrho_vs_pak fit_seconds sweep_seconds
peak_rss_mb rss_before_fit_mb rss_after_fit_mb rss_max_sampled_mb cluster_increase_steps status
""".split()
DISTRIBUTION_FIELDS = ("k_hat", "log_rho", "log_rho_err", "pairs", "gaps", "errors")
FIGURES = (
    "F1_metrics", "F2_cluster_counts", "F3_threshold", "F4_density", "F5_zcrit", "F6_cost",
)


class CheckFailure(RuntimeError):
    def __init__(self, check, message, evidence=None):
        super().__init__(message)
        self.check = check
        self.evidence = evidence or {}


@dataclass(frozen=True)
class Plan:
    kind: str
    datasets: tuple[str, ...]
    configs: tuple[str, ...]
    k_max: int
    grid: tuple[float, ...]

    def keys(self):
        return {(ds, cfg, z) for ds in self.datasets for cfg in self.configs for z in self.grid}

    def config(self):
        return dict(datasets=list(self.datasets), configurations=list(self.configs),
                    Z_grid=list(self.grid), k_max=self.k_max, D_thr=D_THR_DEFAULT,
                    metric=METRIC, seed=0, expected_rows=len(self.keys()),
                    fixed_k={cfg: FIXED[cfg] for cfg in self.configs if cfg in FIXED})


def approved_plan(kind):
    if kind == "ci":
        return Plan(kind, ("SPIR3",), CORE, 100, (1.0, 2.0, 3.0))
    if kind in ("smoke", "colab-smoke"):
        return Plan(kind, ("SPIR2",), CORE, K_MAX, Z_GRID)
    if kind in ("core", "e1"):
        return Plan(kind, tuple(SYNTHETIC_DATASETS), CORE if kind == "core" else E1, K_MAX, Z_GRID)
    raise ValueError(f"Unknown computational run kind {kind!r}")


def env_selection(env, key, approved):
    if key not in env:
        return approved
    values = tuple(value.strip() for value in env[key].split(","))
    if len(set(values)) != len(values) or not set(values) <= set(approved):
        raise ValueError(f"{key} must select unique entries from {approved}")
    return tuple(value for value in approved if value in values)


def plan_from_env(env=os.environ):
    kind = "ci" if env.get("CI") == "true" else env.get("EXP03_RUN_KIND", "render")
    if kind == "render":
        return None
    plan = approved_plan(kind)
    if kind in ("core", "e1"):
        if any(key in env for key in ("EXP03_DATASETS", "EXP03_CONFIGS")):
            raise ValueError(f"Unset EXP03_DATASETS and EXP03_CONFIGS for {kind}")
        return plan
    datasets = env_selection(env, "EXP03_DATASETS",
                             ("SPIR3",) if kind == "ci" else tuple(SYNTHETIC_DATASETS))
    if "EXP03_DATASETS" not in env:
        datasets = plan.datasets
    configs = env_selection(env, "EXP03_CONFIGS", CORE)
    return Plan(kind, datasets, configs, plan.k_max, plan.grid)


def applicable_checks(plan):
    required = {"C2", "C3", "C4", "C10", "C11", "C12"}
    if set(plan.configs) & FIXED.keys():
        required.add("C5")
    if "pak" in plan.configs or plan.kind == "e1":
        required.add("C6")
    if plan.kind in ("ci", "smoke", "colab-smoke", "core"):
        required.add("C8")
    if plan.kind == "e1":
        required |= {"C1", "C8", "C9"}
    optional = set()
    if plan.kind == "core":
        required |= {"C1", "C7"}
    elif "knn20" in plan.configs and plan.grid == Z_GRID:
        optional.add("C7")
    if plan.grid == Z_GRID and "SPIR2" in plan.datasets and "pak" in plan.configs:
        optional.add("C1")
    return required, (required | optional)


def report_check(checks, key, status, reason, **evidence):
    checks[key] = dict(status=status, reason=reason, **evidence)


def require(condition, check, reason):
    if not condition:
        raise CheckFailure(check, reason)


def enforce_checks(checks, plan, *, before_integrity=False):
    required, applicable = applicable_checks(plan)
    require(set(checks) == set(CHECKS), "C12", "Check inventory is incomplete")
    for key in CHECKS:
        record = checks[key]
        status = record.get("status")
        if status == "FAIL":
            raise CheckFailure(key, record["reason"])
        require(status in {"PASS", "PENDING", "REVIEW", "SKIPPED"}, "C12", f"Invalid {key} status")
        if before_integrity and key == "C12":
            continue
        if key not in applicable:
            require(status == "SKIPPED", "C12", f"{key} is outside this run's protocol")
        elif key in required:
            reviewed = key == "C7" and status == "REVIEW" and bool(record.get("resolution"))
            require(status == "PASS" or reviewed, key, f"{key} is {status}: {record.get('reason')}")


def now():
    return datetime.now(timezone.utc).isoformat()


def git(*args, root=ROOT):
    return subprocess.check_output(["git", "-C", str(root), *args], encoding="utf-8").strip()


def canonical_json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def file_hash(path):
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def source_text_hash(path):
    """Identify source content across Git's Windows and Linux checkout line endings."""
    content = path.read_bytes().replace(b"\r\n", b"\n")
    return hashlib.sha256(content).hexdigest()


def array_hash(array):
    array = np.asarray(array)
    digest = hashlib.sha256(canonical_json([array.shape, array.dtype.str]))
    if array.flags.c_contiguous:
        digest.update(memoryview(array).cast("B") if array.size else b"")
    else:
        # The public neighbour arrays can be strided. Avoid a second full-size graph.
        for chunk in np.nditer(array, flags=["external_loop", "buffered", "zerosize_ok"],
                               order="C", buffersize=131072):
            digest.update(chunk.tobytes())
    return digest.hexdigest()


def notebook_code_hash(path):
    notebook = json.loads(path.read_text(encoding="utf-8"))
    code = ["".join(cell["source"]).replace("\r\n", "\n") for cell in notebook["cells"]
            if cell["cell_type"] == "code"]
    return hashlib.sha256(canonical_json(code)).hexdigest()


def source_provenance(root=ROOT):
    return dict(commit=git("rev-parse", "HEAD", root=root),
                branch=git("rev-parse", "--abbrev-ref", "HEAD", root=root),
                status=git("status", "--porcelain=v1", "--untracked-files=all", "--",
                           "src", "notebooks", "scripts", "requirements.txt", root=root),
                files={name: source_text_hash(root / name) for name in SOURCE_FILES},
                raw_file_sha256={name: file_hash(root / name) for name in SOURCE_FILES},
                source_hash_note="Cache identity normalizes source CRLF to LF; raw file hashes are recorded separately.",
                notebook_code_sha256=notebook_code_hash(root / NOTEBOOK),
                pr44_head=PAK_HEAD, pr44_merge=PAK_MERGE,
                pr40_merge=MODEL_MERGE)


def dataset_files(plan):
    return {name: {"upstream_commit": DADAPY_COMMIT, "base_url": BASE_URL,
                   "files": {spec.coords_file: spec.coords_sha256, spec.labels_file: spec.labels_sha256}}
            for name in plan.datasets for spec in [SYNTHETIC_DATASETS[name]]}


def cache_key(plan, source, datasets):
    material = dict(run_kind=plan.kind, configuration=plan.config(), source_files=source["files"],
                    notebook_code_sha256=source["notebook_code_sha256"], datasets=datasets)
    return hashlib.sha256(canonical_json(material)).hexdigest()


def available_ram():
    try:
        available = int(psutil.virtual_memory().available)
        if sys.platform.startswith("linux"):
            for limit, usage in (
                ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"),
                ("/sys/fs/cgroup/memory/memory.limit_in_bytes",
                 "/sys/fs/cgroup/memory/memory.usage_in_bytes"),
            ):
                if Path(limit).is_file():
                    value = Path(limit).read_text().strip()
                    if value != "max":
                        available = min(available, int(value) - int(Path(usage).read_text()))
        if "EXP03_AVAILABLE_RAM_GB" in os.environ:
            cap = float(os.environ["EXP03_AVAILABLE_RAM_GB"])
            if not math.isfinite(cap) or cap <= 0:
                return None
            available = min(available, int(cap * 1e9))
        return max(available, 0)
    except (OSError, ValueError, TypeError, OverflowError, psutil.Error, AttributeError):
        return None


def memory_gate(n, k, centers=None, *, phase, resident=0, graph_present=False):
    graph = 16 * n * k
    saddles = 67 * (centers or 0)**2
    required = saddles if graph_present else max(2 * graph, graph + saddles)
    required = max(0, required - resident)
    available = available_ram()
    evidence = {"phase": phase, "probe_C": centers, "mem_required_bytes": required,
                "mem_available_bytes": available}
    if available is None or 2 * required > available:
        raise CheckFailure("C10", f"{phase}: need {2 * required:,} bytes available "
                           f"for {required:,} modeled bytes; measured {available!r} bytes", evidence)
    return evidence


def rss_mb():
    return psutil.Process().memory_info().rss / 2**20


def peak_rss_mb():
    if sys.platform == "win32":
        return psutil.Process().memory_info().peak_wset / 2**20
    import resource
    divisor = 2**20 if sys.platform == "darwin" else 1024
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / divisor


def data_identity(ds):
    return dict(X_sha256=array_hash(ds.X), y_sha256=array_hash(ds.y))


def graph_identity(graph, dimension):
    return dict(graph_indices_sha256=array_hash(graph.indices),
                graph_distances_sha256=array_hash(graph.distances), d_hex=float(dimension).hex())


def density_identity(density):
    return dict(log_rho_sha256=array_hash(density.log_rho), k_hat_sha256=array_hash(density.k_hat),
                log_rho_err_sha256=array_hash(density.log_rho_err))


def validate_density(cfg, density, k_max):
    kh = density.k_hat
    eps = density.log_rho_err
    if cfg in FIXED:
        k = FIXED[cfg]
        require(density.method == "knn" and np.all(kh == k) and np.all(eps == 1 / np.sqrt(k))
                and np.isfinite(density.log_rho).all(), "C5", f"{cfg} density invariant")
    elif cfg == "pak":
        require(density.method == "pak" and np.issubdtype(kh.dtype, np.integer)
                and np.all((kh >= 3) & (kh <= k_max))
                and np.isfinite(density.log_rho).all(), "C6", "PAk density and k̂ invariant")
        expected = np.sqrt((4.0 * kh + 2) / (kh * (kh - 1)))
        require(np.allclose(eps, expected, rtol=TOL, atol=0), "C6", "PAk uncertainty invariant")


def probe(ds, configs, k_max):
    """Check graph memory, then count preliminary centres without allocating saddle matrices."""
    n = len(ds.X)
    ids = data_identity(ds)
    gate = memory_gate(n, k_max, phase=f"{ds.name} neighbour graph")
    graph = compute_neighbors(ds.X, k_max, metric=METRIC)
    dimension = twonn(graph.distances)
    ids.update(graph_identity(graph, dimension))
    results = {}
    for cfg in configs:
        # Density working storage is covered by the graph stage's headroom.
        memory_gate(n, k_max, phase=f"{ds.name}/{cfg} probe density", resident=16 * n * k_max)
        if cfg == "pak":
            density = pak_density(ds.X, intrinsic_dim=dimension, k_max=k_max,
                                  D_thr=D_THR_DEFAULT, neighbors=graph)
        else:
            density = knn_density(ds.X, FIXED[cfg], intrinsic_dim=dimension, neighbors=graph)
        validate_density(cfg, density, k_max)
        results[cfg] = dict(probe_C=len(find_centers(density)[0]), **density_identity(density))
        del density
    return ids, results, gate["mem_available_bytes"], peak_rss_mb()


def verify_probe(ds, model, ids, expected):
    density = model.density_
    actual = {**data_identity(ds), **graph_identity(density.neighbors, model.intrinsic_dim_)}
    require(actual == ids, "C4", f"{ds.name}: sample order, graph or intrinsic dimension changed")
    actual = dict(probe_C=len(model.prelim_.centers), **density_identity(density))
    require(actual == expected, "C11", f"{ds.name}: probe-to-fit density or centre count changed")


def primary_fit(ds, cfg, plan, ids, expected):
    """Fit via the public model with a fresh Eq. (7) check just before calling it."""
    k_max = plan.k_max
    n = len(ds.X)
    before = rss_mb()
    start = perf_counter()
    gate = memory_gate(n, k_max, expected["probe_C"], phase=f"{ds.name}/{cfg} fit")
    model = DPA(Z=plan.grid[0], density="knn" if cfg in FIXED else "pak", k=FIXED.get(cfg),
                k_max=k_max, D_thr=D_THR_DEFAULT, metric=METRIC).fit(ds.X)
    elapsed = perf_counter() - start
    after = rss_mb()
    verify_probe(ds, model, ids, expected)
    validate_density(cfg, model.density_, k_max)
    return model, dict(fit_seconds=elapsed, rss_before_fit_mb=before, rss_after_fit_mb=after,
                       fit_stage_available_bytes=gate["mem_available_bytes"],
                       mem_available_bytes=gate["mem_available_bytes"],
                       mem_required_bytes=gate["mem_required_bytes"])


def label_identity(labels, halo):
    require(np.all(labels >= 0) and np.all((halo == -1) | (halo == labels)),
            "C3", "Complete and halo labels disagree")
    return dict(labels_sha256=array_hash(labels), labels_halo_sha256=array_hash(halo))


def validate_metrics(row):
    for key, lower in BOUNDS.items():
        value = float(row[key])
        require(math.isfinite(value) and lower - TOL <= value <= 1 + TOL,
                "C3", f"{key}={value!r} outside [{lower}, 1]")
    require(int(row["n_clusters"]) >= 1, "C3", "Cluster count must be positive")


def sweep(ds, cfg, plan, model, fit_seconds, run_id):
    rows = []
    start = perf_counter()
    sampled_rss = rss_mb()
    centers = len(model.prelim_.centers)
    for step, z in enumerate(plan.grid):
        resident = 16 * centers**2 + 16 * model.n_clusters_**2
        memory_gate(len(ds.X), plan.k_max, centers, phase=f"{ds.name}/{cfg} Z={z}",
                    resident=resident, graph_present=True)
        model.set_Z(z)
        sampled_rss = max(sampled_rss, rss_mb())
        k = FIXED.get(cfg)
        row = dict(run_id=run_id, dataset=ds.name, config=cfg, density=model.density_.method,
                   k=k, k_max=plan.k_max, Z=z, step=step, fit_seconds=fit_seconds,
                   intrinsic_dim=model.intrinsic_dim_, T_eff=(2 * z / np.sqrt(k) if k else None),
                   **evaluate_dpa(ds.y, model.labels_, model.labels_halo_),
                   **label_identity(model.labels_, model.labels_halo_))
        validate_metrics(row)
        rows.append(row)
    return rows, dict(sweep_seconds=perf_counter() - start, peak_rss_mb=peak_rss_mb(),
                      rss_max_sampled_mb=sampled_rss,
                      cluster_increase_steps=sum(b["n_clusters"] > a["n_clusters"]
                                                 for a, b in zip(rows, rows[1:])))


def pair_arrays(density, prelim):
    """Collect upper-triangle contacts row by row to avoid a full extra C × C mask."""
    saddle = prelim.saddle_log_rho
    counts = [np.count_nonzero(np.isfinite(row[a + 1:])) for a, row in enumerate(saddle)]
    contact_count = sum(counts)
    required = 96 * contact_count  # indices, gaps, uncertainties and indexing temporaries
    available = available_ram()
    if available is None or 2 * required > available:
        raise CheckFailure("C10", "Insufficient RAM for preliminary-contact diagnostics",
                           dict(phase="contact diagnostics", mem_required_bytes=required,
                                mem_available_bytes=available))
    pairs = np.empty((contact_count, 2), dtype=np.int64)
    offset = 0
    for a, count in enumerate(counts):
        if count:
            pairs[offset:offset + count, 0] = a
            pairs[offset:offset + count, 1] = np.flatnonzero(np.isfinite(saddle[a, a + 1:])) + a + 1
            offset += count
    a, b = pairs.T
    peaks = prelim.centers[pairs]
    gaps = density.log_rho[peaks] - prelim.saddle_log_rho[a, b, None]
    errors = density.log_rho_err[peaks] + prelim.saddle_err[a, b, None]
    return dict(pairs=pairs, gaps=gaps, errors=errors)


def diagnostic_arrays(model):
    density = model.density_
    return dict(k_hat=density.k_hat.copy(), log_rho=density.log_rho.copy(),
                log_rho_err=density.log_rho_err.copy(), **pair_arrays(density, model.prelim_))


def diagnostics(arrays, plan, reference):
    kh, eps = arrays["k_hat"], arrays["log_rho_err"]
    qk = np.quantile(kh, [0, .25, .5, .75, 1])
    qe = np.quantile(eps, [.25, .5, .75])
    zcrit = np.min(arrays["gaps"] / arrays["errors"], axis=1)
    out = dict(zip(("khat_min", "khat_q25", "khat_median", "khat_q75", "khat_max"), qk))
    out.update(zip(("eps_q25", "eps_median", "eps_q75"), qe))
    out.update(khat_censored_frac=float(np.mean(kh == plan.k_max)), n_contact_pairs=len(zcrit))
    if len(zcrit):
        out.update(zip(("zcrit_q10", "zcrit_median", "zcrit_q90"), np.quantile(zcrit, [.1, .5, .9])))
        out["zcrit_frac_below_0.5"] = float(np.mean(zcrit < .5))
        out["zcrit_frac_above_4"] = float(np.mean(zcrit > 4))
    if reference is not None and np.ptp(reference) and np.ptp(arrays["log_rho"]):
        out["spearman_logrho_vs_pak"] = float(spearmanr(reference, arrays["log_rho"]).statistic)
    return out


def best_rows(rows):
    """Use EXP01's three-decimal NMI_halo ties, with the smallest Z as representative."""
    rounded = np.round([float(row["NMI_halo"]) for row in rows], 3)
    maximum = max(rounded)
    return sorted((row for row, score in zip(rows, rounded) if score == maximum),
                  key=lambda row: float(row["Z"]))


def issue16(rows):
    best = best_rows(rows)
    selected = best[0]
    result = {name: selected[name] for name in ("Z", "n_clusters", "NMI_dpa", "NMI_halo")}
    result.update(Zbest=[row["Z"] for row in best],
                  two_cluster_Z=[row["Z"] for row in rows if row["n_clusters"] == 2],
                  cluster_counts={str(row["Z"]): row["n_clusters"] for row in rows},
                  paper={"NMI_dpa": .966, "NMI_halo": .929},
                  deviations_pct={metric: signed_deviation(selected[metric], paper)[0]
                                  for metric, paper in (("NMI_dpa", .966), ("NMI_halo", .929))})
    return result


def experimental_keys(rows):
    return {(row["dataset"], row["config"], float(row["Z"])) for row in rows}


def verify_rows(rows, plan, run_id):
    keys = experimental_keys(rows)
    require(len(rows) == len(keys) and keys == plan.keys(), "C2",
            f"Expected {len(plan.keys())} unique sweep keys, found {len(keys)} in {len(rows)} rows")
    for row in rows:
        cfg = row["config"]
        expected_method = "knn" if cfg in FIXED else cfg
        k = FIXED.get(cfg)
        z = float(row["Z"])
        require(row["run_id"] == run_id and row["density"] == expected_method
                and int(row["k_max"]) == plan.k_max and int(row["step"]) == plan.grid.index(z)
                and (int(row["k"]) == k if k is not None else row["k"] in (None, "")),
                "C2", "Sweep metadata disagrees with the approved matrix")
        if k is not None:
            require(math.isclose(float(row["T_eff"]), 2 * z / np.sqrt(k), rel_tol=TOL),
                    "C3", "Fixed-k effective threshold disagrees with the approved formula")
        else:
            require(row["T_eff"] in ("", None), "C3", "Adaptive threshold must remain pair-specific")
        validate_metrics(row)
        for field in ("labels_sha256", "labels_halo_sha256"):
            require(is_digest(row.get(field)), "C12", f"{field} is missing or invalid")


def is_digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def json_read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def json_write(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_bytes((json.dumps(value, indent=2, allow_nan=False, ensure_ascii=False) + "\n").encode())
    os.replace(tmp, path)


def csv_write(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def historical_check(rows, root=ROOT):
    """Compare new kNN-20 results to the immutable historical EXP01 sweep."""
    source = root / HISTORICAL
    comparison = dict(path=HISTORICAL, evidence_commit=HISTORICAL_COMMIT,
                      source_commit=None, environment=None, differences=[])
    try:
        comparison["sha256"] = file_hash(source)
        history = csv_rows(source)
    except (OSError, ValueError) as exc:
        comparison["differences"].append({"reason": f"Historical evidence unavailable: {exc}"})
        return comparison
    index = {(row["dataset"], float(row["Z"])): row for row in history}
    if len(index) != len(history):
        comparison["differences"].append({"reason": "Duplicate keys in historical evidence"})
    for row in (item for item in rows if item["config"] == "knn20"):
        key = row["dataset"], float(row["Z"])
        old = index.get(key)
        if old is None:
            comparison["differences"].append({"dataset": key[0], "Z": key[1], "reason": "missing"})
            continue
        for metric in ("n_clusters", *BOUNDS):
            a, b = float(old[metric]), float(row[metric])
            if not math.isclose(a, b, abs_tol=0 if metric == "n_clusters" else TOL, rel_tol=0):
                comparison["differences"].append(dict(dataset=key[0], Z=key[1], metric=metric,
                                                       exp01=a, exp03=b))
    return comparison


def make_variant(pak, cfg):
    """Construct V1 or V2 without changing any PAk arrays."""
    kh = pak.k_hat.copy()
    if cfg == E1[0]:
        radii = pak.neighbors.distances[np.arange(len(kh)), kh - 1]
        require(np.all(radii > 0), "C11", "E1 V1 requires a positive radius at every adaptive k")
        d = pak.intrinsic_dim
        log_omega = (d / 2) * np.log(np.pi) - gammaln(d / 2 + 1)
        log_rho = np.log(kh) - log_omega - d * np.log(radii)
    elif cfg == E1[1]:
        log_rho = pak.log_rho.copy()
    else:
        raise ValueError(f"Unexpected E1 configuration {cfg}")
    return DensityResult(log_rho, 1 / np.sqrt(kh), kh, pak.neighbors, pak.intrinsic_dim, cfg)


class ComposedPath:
    """Public preliminary and merge functions exposed through the same sweep attributes."""
    def __init__(self, density, prelim):
        self.density_ = density
        self.prelim_ = prelim
        self.intrinsic_dim_ = density.intrinsic_dim
        self.n_clusters_ = 0

    def set_Z(self, z):
        result = merge_clusters(self.density_, self.prelim_, z)
        self.labels_ = result.labels
        self.labels_halo_ = result.labels_halo
        self.n_clusters_ = result.n_clusters


def composed_fit(ds, density, plan, expected=None):
    centers = len(find_centers(density)[0])
    if expected is not None:
        require(centers == expected, "C11", "E1 centre count differs from its PAk probe")
    before = rss_mb()
    start = perf_counter()
    gate = memory_gate(len(ds.X), plan.k_max, centers, phase=f"{ds.name}/{density.method} composition")
    # Eq. (7) is applied against available RAM with the PAk model already resident.
    prelim = preliminary_clustering(density, ds.X, metric=METRIC)
    require(len(prelim.centers) == centers, "C11", "Composed fit changed preliminary centre count")
    return ComposedPath(density, prelim), dict(
        fit_seconds=perf_counter() - start, probe_C=centers,
        mem_available_bytes=gate["mem_available_bytes"], mem_required_bytes=gate["mem_required_bytes"],
        fit_stage_available_bytes=gate["mem_available_bytes"], rss_before_fit_mb=before,
        rss_after_fit_mb=rss_mb(),
    )


def compare_labels(first, second, check):
    fields = ("Z", "labels_sha256", "labels_halo_sha256")
    require([tuple(row[field] for field in fields) for row in first] ==
            [tuple(row[field] for field in fields) for row in second], check,
            "Complete or halo labels differ on the tested Z grid")


def log_wandb(plan, manifest, rows, diag, directory, sdk=None):
    """Log one sweep with integer W&B steps and the custom Z axis."""
    if sdk is None:
        import wandb as sdk
    row = rows[0]
    cfg = row["config"]
    config = {name: row[name] for name in ("dataset", "density", "k", "k_max", "intrinsic_dim")}
    config.update(D_thr=D_THR_DEFAULT, Z_grid=list(plan.grid), run_id=manifest["run_id"],
                  commit=manifest["source"]["commit"], run_kind=plan.kind, seed=0)
    mode = MODES[plan.kind]
    with sdk.init(**WANDB, mode=mode, name=f"EXP03-{row['dataset']}-{cfg}",
                  job_type=plan.kind, config=config, dir=str(directory)) as run:
        run.define_metric("Z")
        run.define_metric("*", step_metric="Z")
        for point in rows:
            metrics = {name: point[name] for name in ("Z", "n_clusters", *BOUNDS)}
            if point["T_eff"] is not None:
                metrics["T_eff"] = point["T_eff"]
            run.log(metrics, step=point["step"])
        run.log({"sweep": sdk.Table(columns=list(SWEEP_FIELDS),
                                    data=[[point[field] for field in SWEEP_FIELDS] for point in rows])},
                step=len(rows))
        run.summary.update(diag)
        ref = dict(dataset=row["dataset"], config=cfg, mode=mode,
                   id=run.id if mode != "disabled" else None,
                   url=run.url if mode == "online" else None)
        if mode == "online":
            require(bool(ref["url"]), "C12", "Online W&B did not return a run URL")
        return ref


def output_dir(plan, run_id, root=ROOT, env=os.environ):
    if plan.kind == "ci":
        directory = Path(tempfile.mkdtemp(prefix="exp03-ci-")).resolve()
        if directory.is_relative_to(root):
            raise ValueError("The system temporary directory must be outside the repository")
        return directory
    if plan.kind == "colab-smoke":
        require("google.colab" in sys.modules, "C12", "colab-smoke must run on Google Colab")
        base = Path("/content/exp03_colab_smoke")
    else:
        key = "EXP03_OUT_DIR" if plan.kind == "smoke" else "EXP03_STAGING_DIR"
        if not env.get(key):
            raise ValueError(f"{key} must point to a directory outside the repository")
        base = Path(env[key]).resolve()
    if base.resolve().is_relative_to(root):
        raise ValueError("EXP03 computational outputs must be staged outside the repository")
    directory = base / run_id
    directory.mkdir(parents=True, exist_ok=False)
    return directory


def environment():
    try:
        total_ram = psutil.virtual_memory().total
    except (OSError, psutil.Error, AttributeError):
        total_ram = None
    return dict(python=platform.python_version(), os=platform.platform(),
                cpu=platform.processor() or platform.machine(), logical_cpus=os.cpu_count(),
                ram_total_bytes=total_ram, ram_available_start_bytes=available_ram(),
                libraries={name: version(name) for name in ("numpy", "scipy", "scikit-learn",
                                                            "matplotlib", "wandb", "psutil")},
                rss_note="Peak RSS is the process-wide high-water mark in MiB. Before/after "
                         "and maximum sampled RSS are process readings taken during the configuration.")


def base_manifest(plan, source, run_id):
    files = dataset_files(plan)
    required, applicable = applicable_checks(plan)
    checks = {key: {"status": "PENDING" if key in applicable else "SKIPPED",
                    "reason": "Awaiting evidence" if key in applicable else f"Outside {plan.kind} protocol"}
              for key in CHECKS}
    return dict(schema_version=SCHEMA, run_id=run_id, run_kind=plan.kind, status="running",
                started_at=now(), ended_at=None, source=source, environment=environment(),
                config=plan.config(), dataset_files=files, dataset_identities={},
                cache_key=cache_key(plan, source, files), required_checks=sorted(required),
                applicable_checks=sorted(applicable), checks=checks, outputs={}, wandb_runs=[])


def record_configuration(state, plan, ds, cfg, model, fit_info, ids, expected, reference):
    manifest = state["manifest"]
    rows, timing = sweep(ds, cfg, plan, model, fit_info["fit_seconds"], manifest["run_id"])
    arrays = diagnostic_arrays(model)
    n_prelim = len(model.prelim_.centers)
    diag = dict(dataset=ds.name, config=cfg, N=len(ds.X), n_prelim=n_prelim, status="ok",
                **(ids | expected | fit_info | density_identity(model.density_) | timing
                   | diagnostics(arrays, plan, reference)))
    state["rows"].extend(rows)
    state["diagnostics"].append(diag)
    state["arrays"].update({f"{ds.name}__{cfg}__{key}": value for key, value in arrays.items()})
    manifest["wandb_runs"].append(log_wandb(plan, manifest, rows, diag, state["logs"]))
    return rows, arrays["log_rho"]


def record_memory_failure(state, ds, cfg, exc, evidence=None):
    state["memory_failures"].append(dict(dataset=ds.name, config=cfg, reason=str(exc),
                                         **((evidence or {}) | exc.evidence)))
    fields = {key: value for key, value in ((evidence or {}) | exc.evidence).items()
              if key in DIAG_FIELDS}
    detail = {"dataset": ds.name, "config": cfg, "N": len(ds.X),
              "status": f"failed: {exc.check} ({exc})", **fields}
    for row in state["diagnostics"]:
        if (row["dataset"], row["config"]) == (ds.name, cfg):
            row.update(detail)
            break
    else:
        state["diagnostics"].append(detail)


def get_probe(state, ds, configs, plan):
    try:
        ids, probes, available, peak = probe(ds, configs, plan.k_max)
    except CheckFailure as exc:
        if exc.check != "C10":
            raise
        for cfg in plan.configs:
            record_memory_failure(state, ds, cfg, exc)
        return None
    state["manifest"]["dataset_identities"][ds.name] = ids
    for evidence in probes.values():
        evidence.update(graph_probe_available_bytes=available, graph_probe_peak_rss_mb=peak)
    return ids, probes


def probe_signature(evidence):
    return {key: evidence[key] for key in ("probe_C", "log_rho_sha256",
                                          "k_hat_sha256", "log_rho_err_sha256")}


def run_core_configs(state, plan):
    checks = state["manifest"]["checks"]
    needs_repeat = plan.kind in ("ci", "smoke", "colab-smoke")
    for name in plan.datasets:
        ds = load_dataset(name)
        probed = get_probe(state, ds, plan.configs, plan)
        if probed is None:
            continue
        ids, probes = probed
        reference = None
        for cfg in plan.configs:
            print(f"EXP03 {plan.kind}: {name}/{cfg}", flush=True)
            probe_info = probes[cfg]
            expected = probe_signature(probe_info)
            try:
                model, info = primary_fit(ds, cfg, plan, ids, expected)
                try:
                    rows, log_rho = record_configuration(
                        state, plan, ds, cfg, model, info, ids, probe_info,
                        model.density_.log_rho if cfg == "pak" else reference)
                finally:
                    del model
                    gc.collect()
                if cfg == "pak":
                    reference = log_rho
                if cfg == "pak" and name == "SPIR2" and plan.grid == Z_GRID:
                    preflight = issue16(rows)
                    status = "PENDING" if preflight["n_clusters"] == 2 else "FAIL"
                    report_check(checks, "C1", status,
                                 "Issue #16 NMI comparison requires written team confirmation"
                                 if status == "PENDING" else "SPIR2 did not produce 2 clusters at Zbest",
                                 preflight=preflight)
                    if status == "FAIL":
                        raise CheckFailure("C1", checks["C1"]["reason"])
                repeat_cfg = "knn20" if "knn20" in plan.configs else plan.configs[0]
                if needs_repeat and name == plan.datasets[0] and cfg == repeat_cfg:
                    repeated, repeated_info = primary_fit(ds, cfg, plan, ids, expected)
                    try:
                        repeated_rows, _ = sweep(ds, cfg, plan, repeated, repeated_info["fit_seconds"],
                                                 state["manifest"]["run_id"])
                        compare_labels(rows, repeated_rows, "C8")
                    finally:
                        del repeated
                        gc.collect()
                    report_check(checks, "C8", "PASS", f"{name}/{cfg} independent fit matched both labels",
                                 dataset=name, config=cfg,
                                 label_hashes=[{field: row[field] for field in
                                                ("Z", "labels_sha256", "labels_halo_sha256")}
                                               for row in rows])
            except CheckFailure as exc:
                if exc.check != "C10":
                    raise
                record_memory_failure(state, ds, cfg, exc, dict(ids, **probe_info))


def run_e1_configs(state, plan, core_dir, core_manifest):
    checks = state["manifest"]["checks"]
    core_diagnostics = {(row["dataset"], row["config"]): row
                        for row in csv_rows(core_dir / "diagnostics.csv")}
    for name in plan.datasets:
        ds = load_dataset(name)
        probed = get_probe(state, ds, ("pak",), plan)
        if probed is None:
            continue
        ids, probes = probed
        expected = probe_signature(probes["pak"])
        core_pak = core_diagnostics[name, "pak"]
        require(ids == core_manifest["dataset_identities"][name], "C4",
                f"{name}: E1 data, graph or dimension differs from core")
        require(all(core_pak[key] == str(value) for key, value in expected.items()), "C11",
                f"{name}: E1 PAk density or centre count differs from core")
        try:
            pak_model, pak_info = primary_fit(ds, "pak", plan, ids, expected)
            try:
                pak = pak_model.density_
                original, _ = sweep(ds, "pak", plan, pak_model, pak_info["fit_seconds"],
                                    state["manifest"]["run_id"])
                composed, _ = composed_fit(ds, pak, plan, expected["probe_C"])
                try:
                    composed_rows, _ = sweep(ds, "pak", plan, composed, 0,
                                             state["manifest"]["run_id"])
                    compare_labels(original, composed_rows, "C9")
                finally:
                    del composed
                    gc.collect()
                for cfg in plan.configs:
                    try:
                        density = make_variant(pak, cfg)
                        composed, info = composed_fit(ds, density, plan)
                        try:
                            record_configuration(state, plan, ds, cfg, composed, info, ids,
                                                 probes["pak"] | {"probe_C": info["probe_C"]},
                                                 pak.log_rho)
                        finally:
                            del composed, density
                            gc.collect()
                    except CheckFailure as exc:
                        if exc.check != "C10":
                            raise
                        record_memory_failure(state, ds, cfg, exc, ids)
                require(density_identity(pak) == density_identity_from_probe(expected), "C9",
                        "E1 modified the original PAk density arrays")
                after, _ = sweep(ds, "pak", plan, pak_model, pak_info["fit_seconds"],
                                 state["manifest"]["run_id"])
                compare_labels(original, after, "C9")
            finally:
                del pak_model
                gc.collect()
        except CheckFailure as exc:
            if exc.check != "C10":
                raise
            for cfg in plan.configs:
                record_memory_failure(state, ds, cfg, exc, ids)
    if not state["memory_failures"]:
        report_check(checks, "C9", "PASS", "All datasets matched PAk DPA labels before and after E1")


def density_identity_from_probe(expected):
    return {key: value for key, value in expected.items() if key != "probe_C"}


def record_outputs(directory):
    outputs = {}
    for path in sorted(directory.rglob("*")):
        if not path.is_file() or path == directory / "manifest.json":
            continue
        item = dict(sha256=file_hash(path), bytes=path.stat().st_size)
        if path.suffix == ".csv":
            with path.open(newline="", encoding="utf-8") as stream:
                item["rows"] = max(0, sum(1 for _ in csv.reader(stream)) - 1)
        outputs[path.relative_to(directory).as_posix()] = item
    return outputs


def verify_distributions(directory, plan, diagnostic_rows, identities):
    """Require complete, internally consistent regeneration arrays for every configuration."""
    shapes = {(row["dataset"], row["config"]): row for row in diagnostic_rows}
    expected_keys = {(ds, cfg) for ds in plan.datasets for cfg in plan.configs}
    require(len(shapes) == len(diagnostic_rows) and shapes.keys() == expected_keys,
            "C12", "Missing or duplicate diagnostic rows")
    require(set(identities) == set(plan.datasets), "C12", "Dataset identity inventory is incomplete")
    with np.load(directory / "distributions.npz", allow_pickle=False) as archive:
        expected = {f"{ds}__{cfg}__{key}" for ds, cfg in expected_keys for key in DISTRIBUTION_FIELDS}
        require(set(archive.files) == expected and len(archive.files) == len(expected),
                "C12", "Distribution array inventory disagrees with the approved matrix")
        for (ds, cfg), row in shapes.items():
            require(row["status"] == "ok" and int(row["N"]) == SYNTHETIC_DATASETS[ds].n_samples
                    and all(row[key] == value for key, value in identities[ds].items()),
                    "C12", f"Invalid diagnostics for {ds}/{cfg}")
            require(all(is_digest(identities[ds].get(key)) for key in
                        ("X_sha256", "y_sha256", "graph_indices_sha256", "graph_distances_sha256"))
                    and math.isfinite(float.fromhex(identities[ds]["d_hex"]))
                    and float.fromhex(identities[ds]["d_hex"]) > 0, "C12", f"Invalid identity for {ds}")
            require(int(row["probe_C"]) == int(row["n_prelim"]) >= 1,
                    "C12", f"Inconsistent preliminary centres for {ds}/{cfg}")
            for key in DISTRIBUTION_FIELDS:
                array = archive[f"{ds}__{cfg}__{key}"]
                shape = (int(row["N"]),) if key in DISTRIBUTION_FIELDS[:3] else (int(row["n_contact_pairs"]), 2)
                require(array.shape == shape and np.isfinite(array).all(), "C12",
                        f"Invalid {ds}/{cfg}/{key} array")
                if key in DISTRIBUTION_FIELDS[:3]:
                    require(array_hash(array) == row[f"{key}_sha256"], "C12", f"{ds}/{cfg}/{key} hash")
                elif key == "pairs":
                    require(np.issubdtype(array.dtype, np.integer) and np.all(array[:, 0] >= 0)
                            and np.all(array[:, 0] < array[:, 1])
                            and np.all(array[:, 1] < int(row["n_prelim"])),
                            "C12", f"Invalid contacting pair indices for {ds}/{cfg}")
                elif key == "errors":
                    require(np.all(array > 0), "C12", f"Non-positive pair uncertainty for {ds}/{cfg}")


def verify_bundle(directory, plan, source, *, core=None):
    """Verify content and required gates using the original computational run kind."""
    directory = Path(directory)
    require(not directory.is_symlink(), "C12", f"Symlinked bundle {directory}")
    try:
        manifest = json_read(directory / "manifest.json")
        require(manifest["schema_version"] == SCHEMA and manifest["status"] == "complete"
                and manifest["run_kind"] == plan.kind and manifest["config"] == plan.config(),
                "C12", f"Wrong schema, status, or approved configuration in {directory}")
        files = dataset_files(plan)
        key = cache_key(plan, source, files)
        require(manifest["dataset_files"] == files and manifest["cache_key"] == key
                and cache_key(plan, manifest["source"], files) == key,
                "C12", f"Source, notebook code or dataset hashes changed for {directory}")
        if plan.kind == "e1":
            require(core is not None and manifest.get("parent_core") ==
                    {"run_id": core["run_id"], "cache_key": core["cache_key"],
                     "outputs": core["outputs"]},
                    "C12", "E1 belongs to a different core run")
        required, applicable = applicable_checks(plan)
        require(manifest["required_checks"] == sorted(required)
                and manifest["applicable_checks"] == sorted(applicable), "C12", "Check policy mismatch")
        outputs = manifest["outputs"]
        needed = {"sweep.csv", "diagnostics.csv", "distributions.npz", "checks.json", "summary.md",
                  *(f"figures/{name}.png" for name in FIGURES)}
        require(needed <= outputs.keys(), "C12", "Output inventory misses required artifacts")
        require(all(not path.is_symlink() for path in directory.rglob("*")), "C12",
                "Artifact directory contains a symlink")
        require(outputs == record_outputs(directory), "C12", "Missing, corrupted or unexpected artifacts")
        checks = json_read(directory / "checks.json")
        require(checks == manifest["checks"], "C12", "Check report disagrees with manifest")
        enforce_checks(checks, plan)
        if "C1" in required:
            require(valid_github_evidence(checks["C1"].get("confirmation_url", "")),
                    "C1", "C1 is missing a written acceptance reference")
        verify_rows(csv_rows(directory / "sweep.csv"), plan, manifest["run_id"])
        verify_distributions(directory, plan, csv_rows(directory / "diagnostics.csv"),
                             manifest["dataset_identities"])
        refs = manifest["wandb_runs"]
        require(len(refs) == len(plan.datasets) * len(plan.configs) and
                {(ref["dataset"], ref["config"]) for ref in refs} ==
                {(ds, cfg) for ds in plan.datasets for cfg in plan.configs},
                "C12", "W&B run inventory disagrees with the matrix")
        for ref in refs:
            require(ref["mode"] == MODES[plan.kind], "C12", "Unexpected W&B mode")
            if MODES[plan.kind] == "online":
                require(ref["id"] and urlparse(ref["url"]).scheme == "https", "C12",
                        "Canonical bundle requires real online W&B run references")
        if MODES[plan.kind] != "disabled":
            require(len({ref["id"] for ref in refs}) == len(refs) and all(ref["id"] for ref in refs),
                    "C12", "Duplicate or missing W&B run IDs")
    except (ValueError, TypeError, KeyError, AttributeError, OSError, EOFError) as exc:
        raise CheckFailure("C12", f"Invalid bundle {directory}: {exc}") from exc
    return manifest


def published_directory(kind, root=ROOT):
    base = root / "results" / "exp03"
    target = base / kind
    backup = base / f".{kind}.previous"
    return target if target.exists() or not backup.exists() else backup


@contextmanager
def publication_lock(target):
    # OS locks release even if a publisher is killed. Keep the lock outside scientific artifacts.
    token = hashlib.sha256(str(target.resolve()).encode()).hexdigest()
    lock_path = Path(tempfile.gettempdir()) / f"exp03-{token}.lock"
    with lock_path.open("a+b") as lock:
        if lock.tell() == 0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        if sys.platform == "win32":
            import msvcrt
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def publish(directory, plan, source, *, root=ROOT, core=None, replaces=None):
    """Verify on both volumes, then promote using same-volume renames and a recoverable backup."""
    require(plan.kind in ("core", "e1"), "C12", "Only canonical run kinds can publish")
    verify_bundle(directory, plan, source, core=core)
    target = root / "results" / "exp03" / plan.kind
    target.parent.mkdir(parents=True, exist_ok=True)
    backup = target.with_name(f".{target.name}.previous")
    incoming = target.with_name(f".{target.name}.incoming-{uuid4().hex}")
    with ExitStack() as locks:
        if core is not None:
            locks.enter_context(publication_lock(target.with_name("core")))
            parent = verify_bundle(published_directory("core", root), approved_plan("core"), source)
            require(parent["run_id"] == core["run_id"] and parent["outputs"] == core["outputs"],
                    "C12", "Core changed while E1 was running")
        locks.enter_context(publication_lock(target))
        if replaces is not None:
            current = verify_bundle(published_directory(plan.kind, root), plan, source, core=core)
            require(current["run_id"] == replaces, "C12", "Published run changed during attachment")
        try:
            shutil.copytree(directory, incoming)
            verify_bundle(incoming, plan, source, core=core)
            if target.exists():
                # An old backup is redundant while the previous canonical directory is intact.
                if backup.exists():
                    shutil.rmtree(backup)
                os.replace(target, backup)
            try:
                os.replace(incoming, target)
            except BaseException:
                if backup.exists() and not target.exists():
                    os.replace(backup, target)
                raise
            if backup.exists():
                try:
                    shutil.rmtree(backup)
                except OSError as exc:
                    print(f"Verified publication succeeded. Previous bundle retained at {backup}: {exc}")
        finally:
            if incoming.exists():
                shutil.rmtree(incoming)
    return target


def valid_github_evidence(value):
    link = urlparse(value)
    return (link.scheme == "https" and link.netloc == "github.com"
            and link.path == "/nnkhlh376/GROUP_13/issues/16"
            and (link.fragment.startswith("issuecomment-") or link.fragment.startswith("event-")))


def integration_evidence(source, smoke):
    c1 = smoke["checks"]["C1"]
    require(c1.get("preflight", {}).get("n_clusters") == 2, "C1",
            "A successful SPIR2 preflight with two clusters at the selected Z is required")
    location = os.environ.get("EXP03_ISSUE16_CONFIRMATION")
    require(location, "C1", "Issue #16 remains PENDING until the team confirms the NMI comparison")
    confirmation = json_read(Path(location))
    reviewer = confirmation.get("confirmed_by")
    require(valid_github_evidence(confirmation.get("confirmation_url", ""))
            and confirmation.get("preflight_run_id") == smoke["run_id"]
            and confirmation.get("source_commit") == smoke["source"]["commit"]
            and isinstance(reviewer, str) and bool(reviewer.strip()), "C1",
            "Confirmation must identify the written Issue #16 evidence, reviewer, and exact preflight")
    require(smoke["source"]["files"] == source["files"], "C1", "Preflight used different source files")
    return confirmation


def canonical_preconditions(plan, source, checks):
    require(subprocess.run(["git", "-C", str(ROOT), "merge-base", "--is-ancestor", PAK_MERGE,
                            source["commit"]], check=False).returncode == 0,
            "C1", "The checked-out revision must contain the PR #44 merge")
    if plan.kind == "e1":
        directory = published_directory("core")
        core = verify_bundle(directory, approved_plan("core"), source)
        for key in ("C1", "C8"):
            checks[key] = core["checks"][key]
        return directory, core
    for env, kind in (("EXP03_S0_DIR", "ci"), ("EXP03_S1_DIR", "smoke")):
        location = os.environ.get(env)
        require(location, "C8", f"{env} must identify a verified full {kind} smoke run")
        smoke = verify_bundle(Path(location), approved_plan(kind), source)
        if kind == "ci":
            s0 = smoke
    confirmation = integration_evidence(source, smoke)
    report_check(checks, "C1", "PENDING", "Written confirmation recorded; awaiting matching core SPIR2",
                 confirmation_url=confirmation["confirmation_url"], confirmation=confirmation,
                 smoke_preflight=smoke["checks"]["C1"]["preflight"])
    report_check(checks, "C8", "PASS", "Verified S0 and S1 independently reproduced both label arrays",
                 smoke_run_ids=[s0["run_id"], smoke["run_id"]])
    return None, None


def finalize_checks(state, plan, prior_c1):
    rows = state["rows"]
    manifest = state["manifest"]
    checks = manifest["checks"]
    if state["memory_failures"]:
        report_check(checks, "C10", "FAIL", "Approved memory feasibility gate rejected allocations",
                     failures=state["memory_failures"])
        report_check(checks, "C2", "FAIL", f"Collected {len(rows)} of {len(plan.keys())} rows")
        if checks["C1"]["status"] == "PENDING" and "preflight" not in checks["C1"]:
            checks["C1"]["reason"] = "SPIR2 preflight could not reach the PAk fit within available RAM"
        raise CheckFailure("C10", checks["C10"]["reason"])
    verify_rows(rows, plan, manifest["run_id"])
    report_check(checks, "C2", "PASS", f"Complete matrix of {len(rows)} unique rows")
    report_check(checks, "C3", "PASS", "Metrics, cluster counts and halo-label consistency passed")
    report_check(checks, "C4", "PASS", "X, y, neighbour distances and indices, and intrinsic dimension match")
    if "C5" in manifest["applicable_checks"]:
        report_check(checks, "C5", "PASS", "Fixed-k density method, k̂ and standard error match")
    if "C6" in manifest["applicable_checks"]:
        report_check(checks, "C6", "PASS", "PAk density, adaptive-neighbour bounds and uncertainty match")
    report_check(checks, "C10", "PASS", "All graph, fit and sweep allocation estimates fit available RAM")
    report_check(checks, "C11", "PASS", "Density and centre counts match probe and fit")
    if plan.kind == "core":
        require(checks["C1"].get("preflight") == prior_c1.get("smoke_preflight"),
                "C1", "Core SPIR2 differs from the written preflight; obtain fresh confirmation")
        report_check(checks, "C1", "PASS", "SPIR2 reproduced the team-confirmed preflight",
                     confirmation_url=prior_c1["confirmation_url"], confirmation=prior_c1["confirmation"],
                     preflight=checks["C1"]["preflight"])
    if "C7" in manifest["applicable_checks"]:
        comparison = historical_check(rows)
        if not comparison["differences"]:
            report_check(checks, "C7", "PASS", "New kNN-20 rows agree with historical EXP01",
                         historical=comparison)
        else:
            fingerprint = hashlib.sha256(canonical_json(comparison)).hexdigest()
            report_check(checks, "C7", "REVIEW", "Investigate differences against historical EXP01",
                         historical=comparison, comparison_sha256=fingerprint)
            path = os.environ.get("EXP03_C7_RESOLUTION")
            if path:
                resolution = json_read(Path(path))
                if (resolution.get("comparison_sha256") == fingerprint and
                        all(str(resolution.get(key, "")).strip() for key in ("reviewer", "analysis", "url"))
                        and urlparse(resolution["url"]).scheme == "https"):
                    checks["C7"]["resolution"] = resolution
    enforce_checks(checks, plan, before_integrity=True)


def write_science(directory, state):
    csv_write(directory / "sweep.csv", SWEEP_FIELDS, state["rows"])
    csv_write(directory / "diagnostics.csv", DIAG_FIELDS, state["diagnostics"])
    np.savez_compressed(directory / "distributions.npz", **state["arrays"])


def execute(plan):
    """Compute fresh, preserve evidence on failure, and publish only verified canonical bundles."""
    source = source_provenance()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run_id = f"{stamp}-{source['commit'][:7]}-{plan.kind}"
    directory = output_dir(plan, run_id)
    print(f"EXP03 {plan.kind}, revision {source['commit']}, working directory {directory}", flush=True)
    manifest = base_manifest(plan, source, run_id)
    checks = manifest["checks"]
    state = dict(manifest=manifest, rows=[], diagnostics=[], arrays={}, memory_failures=[])
    canonical = plan.kind in ("core", "e1")
    json_write(directory / "manifest.json", manifest)
    core_dir, core = None, None
    science_written = False
    try:
        if canonical:
            try:
                core_dir, core = canonical_preconditions(plan, source, checks)
            except CheckFailure as exc:
                if exc.check == "C1" and ("PENDING" in str(exc) or "confirmation" in str(exc).lower()):
                    report_check(checks, "C1", "PENDING", str(exc))
                raise
        if core is not None:
            manifest["parent_core"] = {key: core[key] for key in ("run_id", "cache_key", "outputs")}
        prior_c1 = checks["C1"].copy()
        # Offline/online SDK bookkeeping stays outside the scientific bundle.
        state["logs"] = Path(tempfile.mkdtemp(prefix=f"{run_id}-wandb-", dir=directory.parent))
        if plan.kind == "e1":
            run_e1_configs(state, plan, core_dir, core)
        else:
            run_core_configs(state, plan)
        finalize_checks(state, plan, prior_c1)
        write_science(directory, state)
        science_written = True
        from scripts.exp03_report import generate_report

        generate_report(directory, plan, core_dir=core_dir)
        current = source_provenance()
        require(cache_key(plan, current, dataset_files(plan)) == manifest["cache_key"]
                and current["commit"] == source["commit"], "C12", "Source changed during execution")
        report_check(checks, "C12", "PASS", "Complete bundle verified against its original run kind")
        json_write(directory / "checks.json", checks)
        manifest.update(status="complete", ended_at=now(), outputs=record_outputs(directory))
        json_write(directory / "manifest.json", manifest)
        verify_bundle(directory, plan, source, core=core)
        if canonical:
            directory = publish(directory, plan, source, core=core)
    except BaseException as exc:
        if isinstance(exc, CheckFailure):
            current_status = checks[exc.check]["status"]
            if current_status not in {"FAIL", "REVIEW"} and not (
                    exc.check == "C1" and current_status == "PENDING" and
                    ("PENDING" in str(exc) or "confirmation" in str(exc).lower())):
                report_check(checks, exc.check, "FAIL", str(exc))
        else:
            report_check(checks, "C12", "FAIL", f"{type(exc).__name__}: {exc}")
        manifest.update(status="failed", ended_at=now(), error=f"{type(exc).__name__}: {exc}")
        if not science_written:
            write_science(directory, state)
        json_write(directory / "checks.json", checks)
        manifest["outputs"] = record_outputs(directory)
        json_write(directory / "manifest.json", manifest)
        print(f"EXP03 {plan.kind} failed. Evidence: {directory}", flush=True)
        raise
    print(f"EXP03 {plan.kind} complete. Artifacts: {directory}", flush=True)
    return directory


def render_selection():
    """Load published core, with E1 only when its parent and artifacts still match."""
    source = source_provenance()
    core = published_directory("core")
    manifest = verify_bundle(core, approved_plan("core"), source)
    e1 = published_directory("e1")
    if e1.exists():
        try:
            extra = verify_bundle(e1, approved_plan("e1"), source, core=manifest)
            print(f"Supplementary cache: {extra['run_id']}")
        except CheckFailure as exc:
            print(f"Supplementary cache rejected: {exc}")
            e1 = None
    else:
        e1 = None
    print(f"Cached core: {manifest['run_id']}, {manifest['source']['commit']}, {manifest['ended_at']}. "
          "Scientific outputs loaded from verified artifacts.")
    return core, e1


def attach_e1_notebook(notebook):
    """Add the executed supplementary notebook as a hashed artifact after nbconvert exits."""
    source = source_provenance()
    plan = approved_plan("e1")
    core = verify_bundle(published_directory("core"), approved_plan("core"), source)
    directory = published_directory("e1")
    manifest = verify_bundle(directory, plan, source, core=core)
    executed = json_read(notebook)
    cells = [cell for cell in executed["cells"] if cell["cell_type"] == "code"]
    require(notebook_code_hash(notebook) == source["notebook_code_sha256"]
            and all(cell.get("execution_count") is not None for cell in cells),
            "C12", "The executed E1 notebook must match the current notebook code")
    outputs = [output for cell in cells for output in cell.get("outputs", [])]
    require(all(output["output_type"] != "error" for output in outputs)
            and any("EXP03 e1 complete" in "".join(output.get("text", "")) for output in outputs)
            and any(manifest["run_id"] in "".join(output.get("text", "")) for output in outputs),
            "C12", "Notebook output does not document this completed E1 run")
    with tempfile.TemporaryDirectory(prefix="exp03-e1-notebook-") as staging:
        bundle = Path(staging) / "e1"
        shutil.copytree(directory, bundle)
        shutil.copyfile(notebook, bundle / "03_ablation_study_e1_executed.ipynb")
        manifest["outputs"] = record_outputs(bundle)
        json_write(bundle / "manifest.json", manifest)
        return publish(bundle, plan, source, core=core, replaces=manifest["run_id"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("run", "verify", "attach-e1-notebook"))
    parser.add_argument("--kind", choices=tuple(MODES))
    parser.add_argument("--directory", type=Path)
    parser.add_argument("--notebook", type=Path)
    args = parser.parse_args()
    if args.command == "run":
        plan = plan_from_env()
        if plan is None:
            render_selection()
        else:
            execute(plan)
    elif args.command == "attach-e1-notebook":
        if args.notebook is None:
            parser.error("attach-e1-notebook requires --notebook")
        print(f"Executed E1 notebook attached to {attach_e1_notebook(args.notebook)}")
    else:
        kind = args.kind or "core"
        plan = approved_plan(kind)
        source = source_provenance()
        core = verify_bundle(published_directory("core"), approved_plan("core"), source) if kind == "e1" else None
        directory = args.directory or published_directory(kind)
        manifest = verify_bundle(directory, plan, source, core=core)
        print(f"{kind}: {manifest['run_id']}, {manifest['config']['expected_rows']} verified rows")
        print(json.dumps({key: item["status"] for key, item in manifest["checks"].items()}, indent=2))


if __name__ == "__main__":
    main()
