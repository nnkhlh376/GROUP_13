"""Prepare a single self-excluded Euclidean graph shared by both estimators."""

from hashlib import sha256 as hash_bytes
import os
from pathlib import Path
import platform

import numpy as np

from src.data import SYNTHETIC_DATASETS, load_dataset
from src.density import compute_neighbors
from src.intrinsic_dimension import twonn

from .common import (
    LOG, PROTOCOL, ROOT, artifact_parser, locate, read_criteria, record_step, repo_state,
    require, sha256, stage, utc_now, write_json,
)


def array_sha256(array):
    return hash_bytes(memoryview(np.ascontiguousarray(array)).cast("B")).hexdigest()


def load_samples(criteria, data_dir):
    if criteria["mode"] == "smoke":
        spec = criteria["M1-S"]
        X = np.random.default_rng(spec["seed"]).standard_normal((spec["n"], spec["features"]))
        return X, {"name": spec["generator"], "file": None, "sha256": None, "seed": spec["seed"]}
    spec = criteria["M1"]
    name = spec["dataset"]
    source = SYNTHETIC_DATASETS[name]
    X = load_dataset(name, data_dir).X
    digest = sha256(data_dir / source.coords_file)
    require(digest == source.coords_sha256 == spec["sha256"], "SPIR2 coordinate checksum mismatch")
    return X, {"name": name, "file": source.coords_file, "sha256": digest}


def ram_gb():
    if os.name == "nt":
        import ctypes
        # MEMORYSTATUSEX starts with two DWORDs and seven unsigned 64-bit fields.
        memory = (ctypes.c_uint64 * 8)()
        ctypes.cast(memory, ctypes.POINTER(ctypes.c_uint32))[0] = ctypes.sizeof(memory)
        return memory[1] / 2**30 if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)) else None
    return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**30


def main():
    parser = artifact_parser(__doc__, k_max=True)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--synthetic", choices=("gaussian2d",))
    inputs.add_argument("--dataset", choices=("SPIR2",))
    parser.add_argument("--n", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw")
    parser.add_argument("--agent-or-person", default="student")
    args = parser.parse_args()
    artifacts, evidence = locate(args)
    with stage(evidence, "prepare_graph") as started:
        criteria = read_criteria(evidence)
        full = criteria["mode"] == "full"
        spec = criteria["M1" if full else "M1-S"]
        require(args.k_max == criteria["k_max"], "k_max differs from the frozen value")
        require(bool(args.dataset) == full, "Dataset and frozen mode differ")
        if not full:
            require((args.synthetic, args.n, args.seed) == (spec["generator"], spec["n"], spec["seed"]),
                    "Synthetic data parameters must match M1-S")
        artifacts.mkdir(parents=True, exist_ok=True)
        require(not any(artifacts.iterdir()) and not (evidence / "metadata.json").exists(),
                "Choose fresh directories for a new graph")
        X, dataset = load_samples(criteria, args.data_dir)
        require(X.shape == (spec["n"], spec["features"]), "Dataset has the wrong shape")
        graph = compute_neighbors(X, args.k_max + 1)
        distances = graph.distances.astype(np.float64, copy=False)
        indices = graph.indices.astype(np.int64, copy=False)
        d = twonn(distances)
        require(np.isfinite(d) and d > 0, "Invalid TWO-NN dimension")
        x_hash = array_sha256(X)
        state = repo_state()
        path = artifacts / "graph.npz"
        np.savez(path, X=X, X_sha256=x_hash, dataset=dataset["name"], dataset_sha256=dataset["sha256"] or "",
                 distances=distances, indices=indices, d=d, d_hex=d.hex(), metric="euclidean",
                 builder="src.density.compute_neighbors", repo_commit=state["repo_commit"])
        metadata = {
            "protocol_version": PROTOCOL, "run": evidence.name, "created_utc": utc_now(),
            "agent_or_person": args.agent_or_person,
            "dataset": dict(dataset, n_samples=X.shape[0], n_features=X.shape[1], X_sha256=x_hash),
            "graph": {"k_columns": args.k_max + 1, "metric": "euclidean", "spot_check_rows": 64,
                      "builder": "src.density.compute_neighbors", **state},
            "intrinsic_dim": {"value": d, "hex": d.hex(), "method": "src.intrinsic_dimension.twonn"},
            "criteria": {"file": "criteria_frozen.json", "sha256": sha256(evidence / "criteria_frozen.json")},
            "artifacts": [], "timings_s": {}, "commands": [],
            "machine": {"os": platform.platform(), "cpu": platform.processor(), "ram_gb": ram_gb()},
        }
        record_step(metadata, "prepare_graph", started, path)
        write_json(evidence / "metadata.json", metadata)
        LOG.info("%d points, %d graph columns, d=%s, X SHA-256 %s",
                 len(X), distances.shape[1], d.hex(), x_hash)


if __name__ == "__main__":
    main()
