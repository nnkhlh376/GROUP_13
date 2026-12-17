"""Finish a staged EXP03 core run after the team resolves its C7 review."""
from __future__ import annotations

import argparse
import hashlib
import shutil
import tempfile
from pathlib import Path
from urllib.parse import urlparse

from scripts.exp03 import (
    ROOT, approved_plan, cache_key, canonical_json, csv_rows, dataset_files,
    enforce_checks, historical_check, json_read, json_write, publish, record_outputs,
    report_check, require, source_provenance, verify_rows,
)
from scripts.exp03_report import generate_report


def recover_core(directory, resolution_path, *, root=ROOT):
    """Reuse the original sweep and W&B references without modifying staged evidence."""
    plan = approved_plan("core")
    source = source_provenance(root)
    require(not directory.is_symlink() and not any(p.is_symlink() for p in directory.rglob("*")),
            "C12", "Staged evidence contains a symlink")
    manifest = json_read(directory / "manifest.json")
    checks = json_read(directory / "checks.json")
    require(manifest["status"] == "failed" and manifest["run_kind"] == "core"
            and manifest["config"] == plan.config() and manifest["checks"] == checks
            and checks["C7"]["status"] == "REVIEW" and checks["C12"]["status"] == "PENDING",
            "C7", "Recovery requires a core run stopped at the C7 review")
    files = dataset_files(plan)
    require(source["commit"] == manifest["source"]["commit"]
            and manifest["cache_key"] == cache_key(plan, source, files),
            "C12", "Run revision, code, configuration or dataset provenance changed")
    outputs = manifest["outputs"]
    require(set(outputs) == {"sweep.csv", "diagnostics.csv", "distributions.npz", "checks.json"}
            and record_outputs(directory) == outputs, "C12", "Staged evidence changed")

    with tempfile.TemporaryDirectory(prefix="exp03-reviewed-", dir=directory.parent) as temp:
        bundle = Path(temp)
        for name in outputs:
            shutil.copyfile(directory / name, bundle / name)
        require(record_outputs(bundle) == outputs, "C12", "Staged evidence changed during copy")
        rows = csv_rows(bundle / "sweep.csv")
        verify_rows(rows, plan, manifest["run_id"])
        comparison = historical_check(rows, root)
        fingerprint = hashlib.sha256(canonical_json(comparison)).hexdigest()
        resolution = json_read(resolution_path)
        require(comparison["differences"] and comparison == checks["C7"]["historical"]
                and fingerprint == checks["C7"]["comparison_sha256"] == resolution.get("comparison_sha256")
                and all(isinstance(resolution.get(key), str) and resolution[key].strip()
                        for key in ("reviewer", "analysis", "url"))
                and urlparse(resolution["url"]).scheme == "https" and urlparse(resolution["url"]).netloc,
                "C7", "Written resolution must match the exact historical comparison")
        checks["C7"]["resolution"] = resolution
        enforce_checks(checks, plan, before_integrity=True)
        generate_report(bundle, plan)
        report_check(checks, "C12", "PASS", "Complete bundle verified after written C7 review")
        json_write(bundle / "checks.json", checks)
        manifest.pop("error", None)
        manifest.update(status="complete", checks=checks, outputs=record_outputs(bundle))
        # Preserve the computation's original timestamps and ID.
        json_write(bundle / "manifest.json", manifest)
        return publish(bundle, plan, source, root=root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    parser.add_argument("--resolution", type=Path, required=True)
    args = parser.parse_args()
    print(f"Verified core artifacts: {recover_core(args.directory, args.resolution)}")


if __name__ == "__main__":
    main()
