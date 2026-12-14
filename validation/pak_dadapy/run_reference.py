"""Run the unmodified DADApy API in the isolated reference environment."""

from hashlib import sha256 as hash_bytes
from importlib.metadata import distribution, version
import json
import platform
import subprocess
import sys
import warnings

import numpy as np

if __package__:
    from . import common
else:
    import common


def array_sha256(array):
    return hash_bytes(memoryview(np.ascontiguousarray(array)).cast("B")).hexdigest()


def main():
    parser = common.artifact_parser(__doc__, k_max=True)
    args = parser.parse_args()
    artifacts, evidence = common.locate(args)
    with common.stage(evidence, "run_reference") as started:
        meta_path = evidence / "metadata.json"
        metadata = common.read_json(meta_path)
        criteria = common.read_criteria(evidence, metadata)
        common.require(args.k_max == criteria["k_max"], "k_max differs from the frozen value")
        graph_path = common.verify_artifact(artifacts, metadata, "graph.npz")
        graph_sha256 = common.sha256(graph_path)
        installed = distribution("dadapy")
        provenance = json.loads(installed.read_text("direct_url.json") or "{}")
        archive = provenance.get("archive_info", {})
        sdist_hash = archive.get("hashes", {}).get("sha256") or archive.get("hash", "").removeprefix("sha256=")
        common.require(installed.version == "0.4.0" and sdist_hash == common.SDIST_SHA256,
                       "Install DADApy 0.4.0 directly from the approved SHA-256-checked source archive")
        pins = {"numpy": "2.2.6", "scipy": "1.15.3", "scikit-learn": "1.6.1", "matplotlib": "3.10.3",
                "tqdm": "4.67.1", "networkx": "3.4.2", "joblib": "1.5.1",
                "setuptools": "80.9.0", "wheel": "0.45.1"}
        common.require(sys.version_info[:2] == (3, 12), "Use the pinned Python 3.12 reference environment")
        for name, expected in pins.items():
            common.require(version(name) == expected, f"Reference pin mismatch: {name} must be {expected}")

        with np.load(graph_path, allow_pickle=False) as graph:
            distances, indices = graph["distances"], graph["indices"]
            d = graph["d"].item()
        n, columns = distances.shape
        k_reference = args.k_max + 1
        common.require(columns == k_reference and indices.shape == distances.shape, "Unexpected graph shape")
        common.require(d.hex() == metadata["intrinsic_dim"]["hex"], "Graph d metadata mismatch")
        with_self = np.empty((n, columns + 1), dtype=np.float64)
        indices_self = np.empty((n, columns + 1), dtype=np.int64)
        with_self[:, 0], with_self[:, 1:] = 0.0, distances
        indices_self[:, 0], indices_self[:, 1:] = np.arange(n), indices
        # Hold hashes independently of any mutation of the arrays passed to the reference.
        distance_hash, index_hash = array_sha256(distances), array_sha256(indices)
        del distances, indices
        with warnings.catch_warnings(record=True) as seen:
            warnings.simplefilter("always")
            from dadapy import Data

            reference = Data(distances=(with_self, indices_self), maxk=k_reference, verbose=False, n_jobs=1)
            reference.set_id(d)
            reference.compute_kstar(alpha=criteria["alpha"])
            reference.compute_density_PAk()

        warnings_text = [f"{item.category.__name__}: {item.message}" for item in seen]
        for warning in warnings_text:
            common.LOG.warning("%s", warning)
        echoed_distances = reference.distances[:, 1:]
        echoed_indices = reference.dist_indices[:, 1:]
        echoed_distance_hash = array_sha256(echoed_distances)
        echoed_index_hash = array_sha256(echoed_indices)
        graph_equal = (echoed_distances.shape == echoed_indices.shape == (n, columns) and
                       echoed_distances.dtype == np.float64 and echoed_indices.dtype == np.int64 and
                       distance_hash == echoed_distance_hash and index_hash == echoed_index_hash)
        ref_dim = float(reference.intrinsic_dim)
        out = artifacts / "reference.npz"
        np.savez(out, kstar=np.asarray(reference.kstar, dtype=np.int64),
                 log_den=np.asarray(reference.log_den, dtype=np.float64),
                 log_den_err=np.asarray(reference.log_den_err, dtype=np.float64),
                 warnings=np.asarray(warnings_text, dtype=str), graph_sha256=graph_sha256, d=ref_dim,
                 d_hex=ref_dim.hex(), graph_equal=graph_equal, distance_sha256=echoed_distance_hash,
                 index_sha256=echoed_index_hash, maxk=k_reference, alpha=criteria["alpha"])
        freeze = evidence / "ref_env_freeze.txt"
        freeze.write_bytes(subprocess.check_output([sys.executable, "-m", "pip", "freeze", "--all"]))
        metadata["reference"] = {
            "package": "dadapy", "version": installed.version, "sdist_sha256": sdist_hash,
            "maxk": k_reference, "alpha": criteria["alpha"], "D_thr_effective": criteria["D_thr"],
            "python": platform.python_version(), "numpy": np.__version__, "scipy": version("scipy"),
            "sklearn": version("scikit-learn"), "platform": common.reference_platform(),
            "os": platform.platform(), "pip_freeze_file": freeze.name, "pip_freeze_sha256": common.sha256(freeze),
        }
        common.record_step(metadata, "run_reference", started, out)
        common.write_json(meta_path, metadata)
        common.LOG.info("Reference graph equal: %s. Reference d=%s. Warnings: %d.",
                        graph_equal, ref_dim.hex(), len(warnings_text))


if __name__ == "__main__":
    main()
