"""EXP03 experiment and artifact contracts without canonical fits or online logging."""
import hashlib
import shutil
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import exp03, exp03_recover
from src.density import DensityResult, NeighborGraph


def test_configuration_and_run_kinds():
    core = exp03.approved_plan("core")
    e1 = exp03.approved_plan("e1")
    assert core.datasets == ("CLUS8", "SPIR2", "AGGR", "SPIR3", "HORSE")
    assert core.configs == ("pak", "knn5", "knn10", "knn20", "knn50")
    assert core.grid == tuple(round(.5 + .1 * step, 1) for step in range(36))
    assert core.k_max == e1.k_max == 1000 and len(core.keys()) == 900 and len(e1.keys()) == 360
    assert set(core.configs).isdisjoint(e1.configs)
    assert len(exp03.approved_plan("smoke").keys()) == 180
    assert len(exp03.plan_from_env({"CI": "true", "EXP03_RUN_KIND": "core"}).keys()) == 15
    assert exp03.plan_from_env({}) is None
    with pytest.raises(ValueError, match="Unset"):
        exp03.plan_from_env({"EXP03_RUN_KIND": "e1", "EXP03_DATASETS": "SPIR2"})
    with pytest.raises(ValueError, match="unique"):
        exp03.plan_from_env({"EXP03_RUN_KIND": "smoke", "EXP03_CONFIGS": "pak,pak"})


@pytest.mark.parametrize("ari", [-.5, -.2, 0, 1, 1 + 5e-13])
def test_ari_is_not_clipped(ari):
    row = dict.fromkeys(exp03.BOUNDS, .6) | {"ARI": ari, "n_clusters": 2}
    exp03.validate_metrics(row)
    assert row["ARI"] == ari


@pytest.mark.parametrize("field,value", [("ARI", -.5001), ("ACC", np.inf), ("FNR_halo", np.nan),
                                        ("NMI_dpa", -.001)])
def test_metric_check_rejects_invalid_values(field, value):
    row = dict.fromkeys(exp03.BOUNDS, .6) | {"n_clusters": 2, field: value}
    with pytest.raises(exp03.CheckFailure, match=field):
        exp03.validate_metrics(row)


def test_memory_gate_at_the_boundary_and_recheck(monkeypatch):
    n, k, centers = 38358, 1000, 5000
    estimate = max(2 * 16 * n * k, 16 * n * k + 67 * centers**2)
    readings = iter((2 * estimate, 2 * estimate - 1, None))
    monkeypatch.setattr(exp03, "available_ram", lambda: next(readings))
    assert exp03.memory_gate(n, k, centers, phase="probe")["mem_required_bytes"] == estimate
    for phase in ("fit", "repeat"):
        with pytest.raises(exp03.CheckFailure) as exc:
            exp03.memory_gate(n, k, centers, phase=phase)
        assert exc.value.check == "C10"
        assert exc.value.evidence["phase"] == phase


def test_graph_and_fit_are_guarded_before_allocation(monkeypatch):
    monkeypatch.setattr(exp03, "available_ram", lambda: None)

    def must_not_allocate(*args, **kwargs):
        pytest.fail("Allocation began before the memory guard")

    monkeypatch.setattr(exp03, "compute_neighbors", must_not_allocate)
    monkeypatch.setattr(exp03.DPA, "fit", must_not_allocate)
    ds = SimpleNamespace(name="TEST", X=np.zeros((101, 2)), y=np.zeros(101))
    plan = exp03.approved_plan("ci")
    with pytest.raises(exp03.CheckFailure) as exc:
        exp03.probe(ds, ("pak",), plan.k_max)
    assert exc.value.check == "C10"
    with pytest.raises(exp03.CheckFailure) as exc:
        exp03.primary_fit(ds, "pak", plan, {}, {"probe_C": 20})
    assert exc.value.check == "C10"


def test_output_isolation(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    smoke = exp03.approved_plan("smoke")
    with pytest.raises(ValueError, match="outside"):
        exp03.output_dir(smoke, "r1", repo, {"EXP03_OUT_DIR": str(repo / "results")})
    target = exp03.output_dir(smoke, "r1", repo, {"EXP03_OUT_DIR": str(tmp_path / "scratch")})
    assert target == tmp_path / "scratch" / "r1"
    with pytest.raises(FileExistsError):
        exp03.output_dir(smoke, "r1", repo, {"EXP03_OUT_DIR": str(tmp_path / "scratch")})


def density_fixture():
    graph = NeighborGraph(np.tile(np.arange(1., 5.), (5, 1)), np.tile(np.arange(4), (5, 1)))
    kh = np.full(5, 4)
    return DensityResult(np.arange(5.), np.sqrt((4.0 * kh + 2) / (kh * (kh - 1))),
                         kh, graph, 2., "pak")


def test_probe_identity_covers_dataset_order_graph_and_density():
    density = density_fixture()
    ds = SimpleNamespace(name="T", X=np.arange(10.).reshape(5, 2), y=np.arange(5))
    original_ids = exp03.data_identity(ds) | exp03.graph_identity(density.neighbors, 2.)
    expected = {"probe_C": 1} | exp03.density_identity(density)
    model = SimpleNamespace(density_=density, intrinsic_dim_=2.,
                            prelim_=SimpleNamespace(centers=np.array([0])))
    exp03.verify_probe(ds, model, original_ids, expected)
    ds.y = ds.y[::-1]
    with pytest.raises(exp03.CheckFailure) as exc:
        exp03.verify_probe(ds, model, original_ids, expected)
    assert exc.value.check == "C4"
    ds.y = ds.y[::-1]
    model.intrinsic_dim_ = np.nextafter(2., 3.)
    with pytest.raises(exp03.CheckFailure) as exc:
        exp03.verify_probe(ds, model, original_ids, expected)
    assert exc.value.check == "C4"
    model.intrinsic_dim_ = 2.
    density.neighbors.distances[0, 0] += 1
    with pytest.raises(exp03.CheckFailure) as exc:
        exp03.verify_probe(ds, model, original_ids, expected)
    assert exc.value.check == "C4"
    density.neighbors.distances[0, 0] -= 1
    density.log_rho_err[0] += 1
    with pytest.raises(exp03.CheckFailure) as exc:
        exp03.verify_probe(ds, model, original_ids, expected)
    assert exc.value.check == "C11"


def test_e1_mutable_array_isolation_and_positive_radius():
    pak = density_fixture()
    before = exp03.density_identity(pak)
    for cfg in exp03.E1:
        variant = exp03.make_variant(pak, cfg)
        assert variant.neighbors is pak.neighbors
        np.testing.assert_allclose(variant.log_rho_err, 1 / np.sqrt(pak.k_hat))
        variant.k_hat[0] -= 1
        variant.log_rho[0] = -7
        variant.log_rho_err[0] = 1
        assert exp03.density_identity(pak) == before
    pak.neighbors.distances[0, -1] = 0.
    with pytest.raises(exp03.CheckFailure, match="positive radius"):
        exp03.make_variant(pak, exp03.E1[0])


def test_e1_composed_path_preserves_both_pak_label_arrays(monkeypatch):
    monkeypatch.setattr(exp03, "available_ram", lambda: 2**30)
    rng = np.random.default_rng(0)
    ds = SimpleNamespace(name="fixture", X=np.concatenate([rng.normal(shift, 1, (12, 2))
                                                           for shift in (-3, 0, 3)]),
                         y=np.repeat([0, -1, 1], 12))
    plan = exp03.Plan("ci", (ds.name,), ("pak",), 10, (1., 2., 3.))
    ids, probes, _, _ = exp03.probe(ds, ("pak",), plan.k_max)
    expected = exp03.probe_signature(probes["pak"])
    direct, _ = exp03.primary_fit(ds, "pak", plan, ids, expected)
    before, _ = exp03.sweep(ds, "pak", plan, direct, 0., "fixture")
    composed, _ = exp03.composed_fit(ds, direct.density_, plan, expected["probe_C"])
    composed_rows, _ = exp03.sweep(ds, "pak", plan, composed, 0., "fixture")
    exp03.compare_labels(before, composed_rows, "C9")
    for cfg in exp03.E1:
        variant = exp03.make_variant(direct.density_, cfg)
        composed, _ = exp03.composed_fit(ds, variant, plan)
        exp03.sweep(ds, cfg, plan, composed, 0., "fixture")
    after, _ = exp03.sweep(ds, "pak", plan, direct, 0., "fixture")
    exp03.compare_labels(before, after, "C9")


def test_hashes_cover_both_label_arrays_and_ignore_notebook_outputs(tmp_path):
    a = np.arange(20).reshape(4, 5)[:, ::2]
    assert exp03.array_hash(a) == exp03.array_hash(a.copy())
    assert exp03.array_hash(a) != exp03.array_hash(a.ravel())
    row = {"Z": 1.0, **exp03.label_identity(np.array([0, 1]), np.array([0, 1]))}
    changed = {"Z": 1.0, **exp03.label_identity(np.array([0, 1]), np.array([-1, 1]))}
    with pytest.raises(exp03.CheckFailure, match="halo"):
        exp03.compare_labels([row], [changed], "C8")
    path = tmp_path / "test.ipynb"
    notebook = {"cells": [{"cell_type": "code", "source": ["x = 1"], "outputs": []}]}
    exp03.json_write(path, notebook)
    original = exp03.notebook_code_hash(path)
    notebook["cells"][0]["outputs"] = [{"text": "result"}]
    exp03.json_write(path, notebook)
    assert exp03.notebook_code_hash(path) == original
    notebook["cells"][0]["source"] = "x = 2"
    exp03.json_write(path, notebook)
    assert exp03.notebook_code_hash(path) != original


def test_source_cache_identity_survives_cross_platform_text_checkout(tmp_path):
    path = tmp_path / "source.py"
    path.write_bytes(b"first = 1\r\nsecond = 2\r\n")
    raw, normalized = exp03.file_hash(path), exp03.source_text_hash(path)
    path.write_bytes(b"first = 1\nsecond = 2\n")
    assert exp03.file_hash(path) != raw
    assert exp03.source_text_hash(path) == normalized


def test_source_provenance_records_relocated_scripts_in_shallow_checkout(tmp_path, monkeypatch):
    for name in exp03.SOURCE_FILES:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"fixture\n")
    notebook = tmp_path / exp03.NOTEBOOK
    notebook.parent.mkdir()
    exp03.json_write(notebook, {"cells": []})
    commit = "a" * 40

    def shallow_git(*args, root):
        assert root == tmp_path
        if args == ("rev-parse", "HEAD"):
            return commit
        if args == ("rev-parse", "--abbrev-ref", "HEAD"):
            return "19-exp03-ablation"
        assert args == ("status", "--porcelain=v1", "--untracked-files=all", "--",
                        "src", "notebooks", "scripts", "requirements.txt")
        return "?? scripts/exp03.py"

    monkeypatch.setattr(exp03, "git", shallow_git)
    source = exp03.source_provenance(tmp_path)
    assert source["commit"] == commit
    assert source["status"] == "?? scripts/exp03.py"
    assert source["pr44_head"] == "28a6d16c020835ab8440612dd6061f98dbd3837d"
    assert {name for name in source["files"] if name.startswith("scripts/")} == {
        "scripts/exp03.py", "scripts/exp03_report.py",
    }
    assert source["raw_file_sha256"].keys() == source["files"].keys()


def make_rows(plan, id_):
    rows = []
    for name in plan.datasets:
        for cfg in plan.configs:
            k = exp03.FIXED.get(cfg)
            for step, z in enumerate(plan.grid):
                rows.append(dict(run_id=id_, dataset=name, config=cfg, density="knn" if k else cfg,
                                 k=k, k_max=plan.k_max, step=step, Z=z, n_clusters=2,
                                 T_eff=2 * z / np.sqrt(k) if k else None, fit_seconds=.1,
                                 intrinsic_dim=2., **dict.fromkeys(exp03.BOUNDS, .5),
                                 labels_sha256="a" * 64, labels_halo_sha256="b" * 64))
    return rows


@pytest.fixture
def bundle(tmp_path, monkeypatch):
    def create(path, id_):
        path.mkdir()
        plan = exp03.approved_plan("core")
        source = dict(files={"src/model.py": "c" * 64}, notebook_code_sha256="d" * 64)
        required, applicable = exp03.applicable_checks(plan)
        rows = make_rows(plan, id_)
        checks = {key: dict(status="PASS" if key in required else "SKIPPED", reason="fixture")
                  for key in exp03.CHECKS}
        checks["C1"]["confirmation_url"] = "https://github.com/nnkhlh376/GROUP_13/issues/16#issuecomment-1"
        diagnostics = []
        distributions = {}
        ids = dict(X_sha256="e" * 64, y_sha256="e" * 64, graph_indices_sha256="e" * 64,
                   graph_distances_sha256="e" * 64, d_hex=float(2).hex())
        for name in plan.datasets:
            spec = replace(exp03.SYNTHETIC_DATASETS[name], n_samples=5)
            monkeypatch.setitem(exp03.SYNTHETIC_DATASETS, name, spec)
            for cfg in plan.configs:
                arrays = {"k_hat": np.full(5, 4), "log_rho": np.ones(5), "log_rho_err": np.ones(5),
                          "pairs": np.array([[0, 1]]), "gaps": np.ones((1, 2)), "errors": np.ones((1, 2))}
                distributions.update({f"{name}__{cfg}__{key}": val for key, val in arrays.items()})
                diagnostics.append(dict(dataset=name, config=cfg, status="ok", N=5, n_contact_pairs=1,
                                        probe_C=2, n_prelim=2, **ids,
                                        **{f"{key}_sha256": exp03.array_hash(arrays[key])
                                           for key in ("k_hat", "log_rho", "log_rho_err")}))
        exp03.write_science(path, {"rows": rows, "diagnostics": diagnostics, "arrays": distributions})
        exp03.json_write(path / "checks.json", checks)
        (path / "summary.md").write_text("fixture", encoding="utf-8")
        (path / "figures").mkdir()
        for fig in exp03.FIGURES:
            (path / "figures" / f"{fig}.png").write_bytes(b"fixture")
        files = exp03.dataset_files(plan)
        manifest = dict(schema_version=exp03.SCHEMA, run_id=id_, run_kind=plan.kind, status="complete",
                        config=plan.config(), checks=checks, dataset_files=files,
                        dataset_identities=dict.fromkeys(plan.datasets, ids), source=source,
                        cache_key=exp03.cache_key(plan, source, files),
                        required_checks=sorted(required), applicable_checks=sorted(applicable),
                        outputs=exp03.record_outputs(path),
                        wandb_runs=[dict(dataset=ds, config=cfg, mode="online", id=f"{ds}-{cfg}",
                                         url=f"https://example.test/{ds}/{cfg}")
                                    for ds in plan.datasets for cfg in plan.configs])
        exp03.json_write(path / "manifest.json", manifest)
        return plan, source, manifest
    return create


def rewrite_manifest(bundle_path, manifest, *, checks=False):
    if checks:
        exp03.json_write(bundle_path / "checks.json", manifest["checks"])
    manifest["outputs"] = exp03.record_outputs(bundle_path)
    exp03.json_write(bundle_path / "manifest.json", manifest)


@pytest.mark.parametrize("damage", ["missing", "corrupt", "incomplete", "duplicate", "pending", "failed",
                                   "stale", "wrong-kind", "missing-check", "review-unresolved"])
def test_integrity_rejects_incomplete_or_invalid_evidence(tmp_path, bundle, damage):
    path = tmp_path / "bundle"
    plan, source, manifest = bundle(path, "r1")
    exp03.verify_bundle(path, plan, source)
    if damage == "missing":
        (path / "distributions.npz").unlink()
    elif damage == "corrupt":
        (path / "summary.md").write_text("corrupt", encoding="utf-8")
    elif damage in ("incomplete", "duplicate"):
        rows = exp03.csv_rows(path / "sweep.csv")
        last = rows.pop()
        if damage == "duplicate":
            rows.append(rows[0])
        assert last != rows[-1]
        exp03.csv_write(path / "sweep.csv", exp03.SWEEP_FIELDS, rows)
        rewrite_manifest(path, manifest)
    elif damage == "stale":
        source = source | {"notebook_code_sha256": "1" * 64}
    elif damage == "wrong-kind":
        manifest["run_kind"] = "render"
        rewrite_manifest(path, manifest)
    else:
        check = "C7" if damage == "review-unresolved" else "C3"
        if damage == "missing-check":
            manifest["checks"].pop(check)
        else:
            manifest["checks"][check]["status"] = {"pending": "PENDING", "failed": "FAIL",
                                                   "review-unresolved": "REVIEW"}[damage]
        rewrite_manifest(path, manifest, checks=True)
    with pytest.raises(exp03.CheckFailure):
        exp03.verify_bundle(path, plan, source)


def test_safe_publication_preserves_previous_bundle(tmp_path, bundle, monkeypatch):
    root = tmp_path / "repo"
    old, new = tmp_path / "old", tmp_path / "new"
    plan, source, _ = bundle(old, "old")
    _, _, new_manifest = bundle(new, "new")
    target = exp03.publish(old, plan, source, root=root)
    new_manifest["status"] = "running"
    rewrite_manifest(new, new_manifest)
    with pytest.raises(exp03.CheckFailure):
        exp03.publish(new, plan, source, root=root)
    assert exp03.verify_bundle(target, plan, source)["run_id"] == "old"
    new_manifest["status"] = "complete"
    rewrite_manifest(new, new_manifest)
    real_replace = exp03.os.replace

    def interrupted_promotion(src, dst):
        if ".incoming-" in Path(src).name and Path(dst) == target:
            assert exp03.published_directory("core", root).name == ".core.previous"
            raise OSError("interrupted")
        return real_replace(src, dst)

    with monkeypatch.context() as patch:
        patch.setattr(exp03.os, "replace", interrupted_promotion)
        with pytest.raises(OSError, match="interrupted"):
            exp03.publish(new, plan, source, root=root)
    assert exp03.verify_bundle(target, plan, source)["run_id"] == "old"
    exp03.publish(new, plan, source, root=root)
    assert exp03.verify_bundle(target, plan, source)["run_id"] == "new"


@pytest.mark.parametrize("damage", [None, "wrong-review", "changed-sweep"])
def test_c7_recovery_reuses_verified_staged_science(tmp_path, bundle, monkeypatch, damage):
    plan = exp03.Plan("core", ("SPIR2",), ("pak", "knn20"), 100, (1.0, 2.0, 3.0))

    def core_plan(kind):
        assert kind == "core"
        return plan

    monkeypatch.setattr(exp03, "approved_plan", core_plan)
    monkeypatch.setattr(exp03_recover, "approved_plan", core_plan)
    stage = tmp_path / "stage"
    _, source, manifest = bundle(stage, "staged-run")
    source["commit"] = "c" * 40
    monkeypatch.setattr(exp03_recover, "source_provenance", lambda root: source)
    old_outputs = stage / "figures"
    old_outputs.rename(tmp_path / "expected-figures")
    (stage / "summary.md").rename(tmp_path / "expected-summary.md")
    repository = tmp_path / "repository"
    history = repository / exp03.HISTORICAL
    history.parent.mkdir(parents=True)
    rows = exp03.csv_rows(stage / "sweep.csv")
    old = dict(next(row for row in rows if row["config"] == "knn20"), NMI_halo="0")
    exp03.csv_write(history, exp03.SWEEP_FIELDS, [old])
    comparison = exp03.historical_check(rows, repository)
    fingerprint = hashlib.sha256(exp03.canonical_json(comparison)).hexdigest()
    exp03.report_check(manifest["checks"], "C7", "REVIEW", "Historical differences",
                       historical=comparison, comparison_sha256=fingerprint)
    exp03.report_check(manifest["checks"], "C12", "PENDING", "Awaiting evidence")
    manifest.update(status="failed", error="CheckFailure", ended_at="2026-12-17T12:00:00+00:00")
    rewrite_manifest(stage, manifest, checks=True)
    resolution_path = tmp_path / "resolution.json"
    resolution = dict(comparison_sha256="wrong" if damage == "wrong-review" else fingerprint,
                      reviewer="reviewer", analysis="Differences reviewed", url="https://example.test/review")
    exp03.json_write(resolution_path, resolution)

    def generate_report(directory, recovered_plan):
        assert recovered_plan == plan
        assert exp03.csv_rows(directory / "sweep.csv") == rows
        shutil.copytree(tmp_path / "expected-figures", directory / "figures")
        shutil.copyfile(tmp_path / "expected-summary.md", directory / "summary.md")

    monkeypatch.setattr(exp03_recover, "generate_report", generate_report)
    if damage == "changed-sweep":
        (stage / "sweep.csv").write_text("corrupt", encoding="utf-8")
    if damage:
        with pytest.raises(exp03.CheckFailure) as exc:
            exp03_recover.recover_core(stage, resolution_path, root=repository)
        assert exc.value.check == ("C7" if damage == "wrong-review" else "C12")
        assert not exp03.published_directory("core", repository).exists()
        return

    target = exp03_recover.recover_core(stage, resolution_path, root=repository)
    recovered = exp03.verify_bundle(target, plan, source)
    assert recovered["run_id"] == manifest["run_id"]
    assert recovered["ended_at"] == manifest["ended_at"]
    assert recovered["wandb_runs"] == manifest["wandb_runs"]
    assert recovered["checks"]["C7"]["resolution"] == resolution
    assert exp03.json_read(stage / "manifest.json") == manifest


def test_wandb_logging_custom_axis_integer_steps_and_modes(tmp_path):
    class Run:
        id = "offline-id"
        url = None

        def __init__(self):
            self.summary = {}
            self.calls = []

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            self.calls.append("finished")

        def define_metric(self, name, **kwargs):
            self.calls.append((name, kwargs))

        def log(self, value, *, step):
            assert type(step) is int
            self.calls.append((step, value))

    for kind, expected_mode in (("ci", "disabled"), ("smoke", "offline")):
        plan = exp03.approved_plan(kind)
        run = Run()
        init_args = {}

        def init(**kwargs):
            init_args.update(kwargs)
            return run

        sdk = SimpleNamespace(init=init, Table=lambda **kw: kw)
        rows = make_rows(plan, "r1")[:len(plan.grid)]
        ref = exp03.log_wandb(plan, {"run_id": "r1", "source": {"commit": "commit"}},
                             rows, {"n_prelim": 7}, tmp_path, sdk)
        assert ref["mode"] == init_args["mode"] == expected_mode and ref["url"] is None
        assert init_args["project"] == "GROUP_13" and init_args["group"] == "EXP03"
        assert run.calls[:2] == [("Z", {}), ("*", {"step_metric": "Z"})]
        for row, (step, metrics) in zip(rows, run.calls[2:]):
            assert step == row["step"] and metrics["Z"] == row["Z"]
        assert run.summary["n_prelim"] == 7 and run.calls[-1] == "finished"


def test_spir2_preflight_uses_smallest_rounded_best_z():
    rows = [
        dict(zip(("Z", "n_clusters", "NMI_dpa", "NMI_halo"), vals))
        for vals in [(2.8, 3, .95, .75), (2.9, 2, .966, .9291), (3.0, 2, .967, .9294)]
    ]
    result = exp03.issue16(rows)
    assert result["Z"] == 2.9 and result["Zbest"] == [2.9, 3.0]
    assert result["deviations_pct"]["NMI_dpa"] == 0
    assert result["deviations_pct"]["NMI_halo"] > 0
