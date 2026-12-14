"""Verify the graph and save production PAk output and solver diagnostics."""

from pathlib import Path
import platform

import numpy as np
import scipy
from scipy.stats import chi2
import sklearn

from src.density import NeighborGraph, _pak_density, _validate_neighbor_graph
from src.intrinsic_dimension import twonn

from .common import (
    LOG, ROOT, artifact_parser, locate, read_criteria, read_json, record_step, repo_state,
    require, sha256, stage, verify_artifact, write_json,
)
from .prepare_graph import array_sha256, load_samples


def load_graph(path, metadata):
    with np.load(path, allow_pickle=False) as data:
        X = data["X"]
        graph = NeighborGraph(data["distances"], data["indices"])
        dataset = metadata["dataset"]
        require(X.dtype == np.float64 and X.shape == (dataset["n_samples"], dataset["n_features"]),
                "Stored coordinates have the wrong shape or dtype")
        require(array_sha256(X) == data["X_sha256"].item() == dataset["X_sha256"],
                "Coordinate checksum mismatch")
        require(data["dataset"].item() == dataset["name"] and
                data["dataset_sha256"].item() == (dataset["sha256"] or ""), "Dataset identity mismatch")
        d = data["d"].item()
        require(d.hex() == data["d_hex"].item() == metadata["intrinsic_dim"]["hex"] ==
                float(metadata["intrinsic_dim"]["value"]).hex(), "Intrinsic dimension metadata mismatch")
        graph_meta = metadata["graph"]
        require(data["metric"].item() == graph_meta["metric"] == "euclidean" and
                data["builder"].item() == graph_meta["builder"] == "src.density.compute_neighbors" and
                data["repo_commit"].item() == graph_meta["repo_commit"], "Graph provenance mismatch")
    require(graph.distances.dtype == np.float64 and graph.indices.dtype == np.int64 and
            graph.distances.shape == graph.indices.shape == (len(X), graph_meta["k_columns"]),
            "Unexpected graph shape or dtype")
    return X, graph, d


def verify_geometry(X, graph, d):
    _validate_neighbor_graph(graph, len(X), graph.k_max)
    require(np.all(graph.distances[:, 0] > 0), "Duplicate points in validation graph")
    require(twonn(graph.distances).hex() == d.hex(), "Stored TWO-NN dimension differs from recomputation")
    rows = np.random.default_rng(12345).choice(len(X), size=64, replace=False)
    expected = np.linalg.norm(X[rows, None] - X[graph.indices[rows]], axis=-1)
    error = float(np.max(np.abs(expected - graph.distances[rows]) / expected))
    require(np.isfinite(error) and error <= 1e-12, "Graph failed the Euclidean distance spot check")
    return error


def main():
    parser = artifact_parser(__doc__, k_max=True)
    parser.add_argument("--dthr", choices=("chi2", "23.928"), required=True)
    parser.add_argument("--tag", choices=("default_thr",))
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "raw")
    args = parser.parse_args()
    artifacts, evidence = locate(args)
    step = "run_ours_default_thr" if args.tag else "run_ours"
    with stage(evidence, step) as started:
        meta_path = evidence / "metadata.json"
        metadata = read_json(meta_path)
        criteria = read_criteria(evidence, metadata)
        require(args.k_max == criteria["k_max"], "k_max differs from frozen value")
        require((args.tag is None and args.dthr == "chi2") or (args.tag and args.dthr == "23.928"),
                "Use chi2 for the primary run and 23.928 for the default_thr run")
        if args.tag:
            verify_artifact(artifacts, metadata, "ours.npz")
        threshold = criteria["default_D_thr"] if args.tag else criteria["D_thr"]
        require(abs(float(chi2.isf(criteria["alpha"], 1)) - criteria["D_thr"]) <=
                np.spacing(criteria["D_thr"]), "Unexpected primary chi-square quantile")
        graph_path = verify_artifact(artifacts, metadata, "graph.npz")
        X, graph, d = load_graph(graph_path, metadata)
        X_check, dataset = load_samples(criteria, args.data_dir)
        require(array_sha256(X_check) == array_sha256(X) and np.array_equal(X_check, X),
                "Independent dataset reload differs in coordinates or order")
        require(all(metadata["dataset"][key] == value for key, value in dataset.items()),
                "Independent dataset reload differs in provenance")
        error = verify_geometry(X, graph, d)
        state = repo_state()
        require(state["source_sha256"] == metadata["graph"]["source_sha256"],
                "Project source changed after building the graph")
        diagnostics = []
        result = _pak_density(X, d, args.k_max, threshold, graph, diagnostics=diagnostics)
        require(result.neighbors is graph, "Estimator did not preserve supplied graph identity")
        path = artifacts / ("ours_default_thr.npz" if args.tag else "ours.npz")
        np.savez(path, k_hat=result.k_hat.astype(np.int64, copy=False), log_rho=result.log_rho,
                 log_rho_err=result.log_rho_err, D_thr=threshold, d=result.intrinsic_dim,
                 d_hex=result.intrinsic_dim.hex(), graph_sha256=sha256(graph_path),
                 n_iter=np.array([item.n_iter for item in diagnostics], dtype=np.int32),
                 **{field: np.array([getattr(item, field) for item in diagnostics], dtype=np.float64)
                    for field in ("a", "h", "tau", "err_bound", "grad_resid")})
        metadata["graph"]["spot_check_max_rel_err"] = error
        metadata["ours_default_thr" if args.tag else "ours"] = {
            **state, "k_max": args.k_max, "D_thr": threshold, "python": platform.python_version(),
            "numpy": np.__version__, "scipy": scipy.__version__, "sklearn": sklearn.__version__,
            "dataset_reload_equal": True, "graph_identity_preserved": True,
        }
        record_step(metadata, step, started, path)
        write_json(meta_path, metadata)
        LOG.info("k_hat in [%d, %d], %.6f censored, maximum distance error %.3g",
                 result.k_hat.min(), result.k_hat.max(), np.mean(result.k_hat == args.k_max), error)


if __name__ == "__main__":
    main()
