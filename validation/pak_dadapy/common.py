"""Shared files and provenance checks for the project and reference environments."""

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
from hashlib import file_digest
import json
import logging
import os
from pathlib import Path
import platform
import shlex
import subprocess
import sys

PROTOCOL = "PAk_Unified_Academic_Research_V1.3_Final / Section 9"
ALPHA = 1e-6
PRIMARY_THRESHOLD = 23.928126976934827
DEFAULT_THRESHOLD = 23.928
SDIST_SHA256 = "437d7ae424f1569bbb3e8bb6570871a87e84616987a0ea7c42e0aaed4a93790b"
SPIR2_SHA256 = "6468935be3e8831f6a070513ad9bbea6b44475007dd5cb1c5c0bfac72ffdadc4"
ROOT = Path(__file__).resolve().parents[2]
LOG = logging.getLogger("pak_validation")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def json_text(value):
    return json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_bytes(json_text(value).encode("utf-8"))
    temp.replace(path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def criteria_for(mode):
    require(mode in ("full", "smoke"), "Unknown criteria mode")
    full = mode == "full"
    n = 38_358 if full else 2000
    return {
        "protocol_version": PROTOCOL,
        "mode": mode,
        "k_max": 1000 if full else 200,
        "alpha": ALPHA,
        "D_thr": PRIMARY_THRESHOLD,
        "default_D_thr": DEFAULT_THRESHOLD,
        ("M1" if full else "M1-S"): (
            {"dataset": "SPIR2", "n": n, "features": 2, "sha256": SPIR2_SHA256}
            if full else {"generator": "gaussian2d", "seed": 12345, "n": n, "features": 2}
        ),
        "M2": "bitwise graph equality",
        "M3": "bitwise intrinsic dimension equality",
        "M4": {"tol_h": 1e-13, "roundoff_multiplier": 16, "max_grad_resid": 1e-8,
               "all_finite": True, "epsilon_equation": 25},
        "M5": {"max_abs_median_offset_error": 1e-6},
        "M6": {"likelihood_tolerance_multiplier": 1e-10},
        "T1": {"min_agreement": 0.9999, "max_mismatches": n // 10_000,
               "max_abs_delta_k": 1, "max_relative_threshold_gap": 1e-6, "unexplained": 0},
        "T2": {"max_epsilon_difference": 1e-12},
        "T3": {"median": 1e-6, "p99": 1e-4, "rmse": 1e-4, "max": 5e-3},
        "T4": {"max_abs_diff_over_epsilon": 0.1},
        "RQ": {"max_abs_diagnostic_spearman": 0.5, "early_stopping_factor": 2},
        "R1": ["raw offset -log(N)", "recorded reference warnings", "secondary threshold changes"],
        "outcome_order": ["FAIL", "REVIEW_REQUIRED", "PASS"],
    }


def read_criteria(evidence, metadata=None):
    path = evidence / "criteria_frozen.json"
    content = path.read_bytes()
    approved = criteria_for(json.loads(content)["mode"])
    require(content == json_text(approved).encode("utf-8"), "Frozen criteria differ from V1.3 Final")
    if metadata is not None:
        require(metadata["protocol_version"] == PROTOCOL, "Wrong metadata protocol")
        require(metadata["criteria"] == {"file": path.name, "sha256": sha256(path)},
                "Frozen criteria checksum mismatch")
    return approved


def artifact_parser(description, *, k_max=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--artifacts", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    if k_max:
        parser.add_argument("--k-max", type=int, required=True)
    return parser


def locate(args):
    artifacts, evidence = args.artifacts.resolve(), args.evidence.resolve()
    require(not artifacts.is_relative_to(ROOT), "Large artifacts must be outside the repository")
    require(not evidence.is_relative_to(artifacts) and not artifacts.is_relative_to(evidence),
            "Artifact and evidence directories must be separate")
    return artifacts, evidence


def verify_artifact(artifacts, metadata, name):
    entries = [item for item in metadata["artifacts"] if item["name"] == name]
    require(Path(name).name == name and len(entries) == 1 and entries[0]["dir"] == "ART",
            f"Expected one artifact manifest entry for {name}")
    path = artifacts / name
    require(path.stat().st_size == entries[0]["bytes"] and sha256(path) == entries[0]["sha256"],
            f"Artifact checksum or size mismatch: {name}")
    return path


def record_step(metadata, step, started, *files):
    metadata["timings_s"][step] = round(started.elapsed, 6)
    metadata["commands"].append(started.command)
    for path in files:
        metadata["artifacts"] = [row for row in metadata["artifacts"] if row["name"] != path.name]
        metadata["artifacts"].append({
            "name": path.name, "dir": "ART", "bytes": path.stat().st_size, "sha256": sha256(path),
        })


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def repo_state():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    return {
        "repo_commit": git("rev-parse", "HEAD"),
        "repo_dirty": bool(git("status", "--porcelain")),
        "source_sha256": {
            name: sha256(ROOT / name)
            for name in ("src/density.py", "src/intrinsic_dimension.py", "src/data.py")
        },
    }


def reference_platform():
    if platform.system() == "Windows":
        return "Windows"
    if "microsoft" in platform.release().lower():
        return "WSL2"
    if "COLAB_RELEASE_TAG" in os.environ or "COLAB_GPU" in os.environ:
        return "Colab"
    return platform.system()


class Stage:
    def __init__(self, start):
        self.start = start
        args = [sys.executable, *sys.orig_argv[1:]]
        self.command = subprocess.list2cmdline(args) if os.name == "nt" else shlex.join(args)

    @property
    def elapsed(self):
        from time import perf_counter
        return perf_counter() - self.start


@contextmanager
def stage(evidence, name):
    from time import perf_counter

    logs = evidence / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    handle = logging.FileHandler(logs / f"{name}.log", mode="a", encoding="utf-8")
    handle.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
    LOG.setLevel(logging.INFO)
    LOG.addHandler(handle)
    started = Stage(perf_counter())
    try:
        LOG.info("%s", started.command)
        yield started
        LOG.info("Finished in %.3f s", started.elapsed)
    except Exception:
        LOG.exception("Stage failed")
        raise
    finally:
        LOG.removeHandler(handle)
        handle.close()
