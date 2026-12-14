"""Audit saved PAk evidence with the frozen Section 9 rules."""

import csv
import math
from pathlib import Path

import numpy as np
from scipy.optimize import brentq
from scipy.special import gammaln, logsumexp
from scipy.stats import spearmanr

from .common import (
    LOG, ROOT, SDIST_SHA256, artifact_parser, locate, read_criteria, read_json, record_step,
    require, sha256, stage, verify_artifact, write_json,
)
from .prepare_graph import array_sha256, load_samples
from .run_ours import load_graph, verify_geometry


def read_arrays(path):
    with np.load(path, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def independent_shells(radii, d, log_omega):
    """Reconstruct shell volumes from the saved radii for the independent audit."""
    logs = log_omega + d * np.log(radii)
    # Factor r_hi**d out of each difference. expm1 also preserves exact zero gaps.
    with np.errstate(divide="ignore"):
        logs[1:] += np.log(-np.expm1(-d * np.log1p(np.diff(radii) / radii[:-1])))
    return logs


def audit_fit(shells, theta, a, opts):
    ranks = np.arange(1, shells.size + 1, dtype=float)
    offsets = ranks - ranks.mean()
    log_terms = (shells - shells.max()) + a * ranks
    plus, minus = offsets > 0, offsets < 0
    # Weighted logsumexp supplies an independent reconstruction of P and N.
    p = logsumexp(log_terms[plus], b=offsets[plus])
    n = logsumexp(log_terms[minus], b=-offsets[minus])
    tau = opts["tol_h"] + opts["roundoff_multiplier"] * np.finfo(float).eps * (abs(p) + abs(n) + 1)
    rates = np.exp(theta + shells + a * ranks)
    g = max(abs(rates.mean() - 1), abs(np.dot(ranks, rates) / ranks.sum() - 1))
    return p - n, tau, g


def likelihood_gap(shells, theta, slope, theta_ref):
    """Optimize only the reference slope using the original S1 score and Brent's method."""
    ranks = np.arange(1, shells.size + 1, dtype=float)
    sum_ranks = ranks.sum()
    log_rank_terms = shells + theta_ref + np.log(ranks)

    def slope_score(a):
        return logsumexp(log_rank_terms + a * ranks) - math.log(sum_ranks)

    lo, hi = -1.0, 1.0
    while slope_score(lo) > 0:
        lo *= 2
    while slope_score(hi) < 0:
        hi *= 2
    a_ref = brentq(slope_score, lo, hi, xtol=1e-15)
    our_log_rates = shells + theta + slope * ranks
    change = (theta_ref - theta) + (a_ref - slope) * ranks
    ours = theta * len(ranks) + slope * sum_ranks - np.exp(our_log_rates).sum()
    # Cancel the common terms of the two likelihoods before subtraction.
    delta = np.sum(np.exp(our_log_rates) * np.expm1(change) - change)
    return float(delta), float(ours)


def decision_statistics(graph, point, k, d, log_omega):
    """Evaluate the deciding LRT independently from the point and neighbour radii."""
    j = int(graph.indices[point, k - 1])
    r, s = sorted((graph.distances[point, k - 2], graph.distances[j, k - 2]))
    log_ratio = math.log1p((s - r) / r) if r >= s / 2 else math.log(s) - math.log(r)
    x = d * log_ratio / 2
    log_cosh = math.log1p(2 * math.sinh(x / 2) ** 2) if x <= 1 else x - math.log(2) + math.log1p(math.exp(-2 * x))
    log_v1, log_v2 = log_omega + d * math.log(r), log_omega + d * math.log(s)
    direct = -2 * (k - 1) * (log_v1 + log_v2 - 2 * np.logaddexp(log_v1, log_v2) + math.log(4))
    return 4 * (k - 1) * log_cosh, float(direct)


def distribution(values):
    return {**{label: float(np.quantile(values, q))
               for label, q in (("p50", .5), ("p90", .9), ("p99", .99), ("p99_9", .999))},
            "mean": float(values.mean()), "rmse": float(np.sqrt(np.mean(values**2))),
            "max": float(values.max())}


def correlation(a, b):
    if np.all(a == a[0]) or np.all(b == b[0]):
        return None
    return float(spearmanr(a, b).statistic)


def write_csv(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def verify_manifest(artifacts, evidence, metadata, criteria, *, completed=False):
    names = {item["name"] for item in metadata["artifacts"]}
    required = {"graph.npz", "ours.npz", "reference.npz"}
    if criteria["mode"] == "full":
        required.add("ours_default_thr.npz")
    if completed:
        required.add("per_point.csv")
    require(required <= names, f"Incomplete artifacts: {sorted(required - names)}")
    require({path.name for path in artifacts.iterdir()} == names, "Untracked or missing artifact files")
    paths = {name: verify_artifact(artifacts, metadata, name) for name in names}
    reference = metadata["reference"]
    require(reference["package"] == "dadapy" and reference["version"] == "0.4.0" and
            reference["sdist_sha256"] == SDIST_SHA256, "Reference is not the pinned build")
    require(sha256(evidence / "ref_env_freeze.txt") == reference["pip_freeze_sha256"],
            "Reference environment freeze checksum mismatch")
    if completed:
        summary = read_json(evidence / "summary.json")
        require(summary["criteria_sha256"] == metadata["criteria"]["sha256"], "Summary criteria hash mismatch")
        require(sha256(evidence / "unequal_khat_and_outliers.csv") == summary["evidence_csv_sha256"],
                "Discrepancy evidence checksum mismatch")
        require(sha256(evidence / "summary.json") == metadata["summary_sha256"], "Summary checksum mismatch")
    return paths


def verify_solver_output(output, n, K):
    for name in ("k_hat", "log_rho", "log_rho_err", "a", "n_iter", "h", "tau", "err_bound", "grad_resid"):
        require(output[name].shape == (n,), f"Unexpected shape of {name}")
    k = output["k_hat"]
    require(k.dtype == np.int64 and np.all((3 <= k) & (k <= K)), "Invalid project k_hat")
    k = k.astype(np.float64)
    expected = np.sqrt((4 * k + 2) / ((k - 1) * k))
    return (
        all(np.isfinite(output[name]).all() for name in
            ("log_rho", "log_rho_err", "a", "h", "tau", "err_bound", "grad_resid"))
        and np.array_equal(output["log_rho_err"], expected)
        and np.all((0 <= output["n_iter"]) & (output["n_iter"] <= 100))
        and np.all(output["err_bound"] >= 0)
        and np.all(np.abs(output["h"]) <= output["tau"])
        and np.all(output["tau"] > 0)
    )


def classify(mandatory, tolerance, investigations, flags, unexplained):
    failures = [key for key, passed in mandatory.items() if not passed]
    violations = [key for key, passed in tolerance.items() if not passed]
    if failures or any(investigations.get("ours_caused", {}).get(key) for key in violations):
        return "FAIL", failures, violations
    if violations or flags or unexplained:
        return "REVIEW_REQUIRED", failures, violations
    return "PASS", failures, violations


def compare(paths, metadata, criteria, data_dir, investigations):
    X, graph, d = load_graph(paths["graph.npz"], metadata)
    K = criteria["k_max"]
    N = len(X)
    full = criteria["mode"] == "full"
    dataset, dataset_meta = load_samples(criteria, data_dir)
    require(graph.k_max == K + 1 and verify_geometry(X, graph, d) <= 1e-12, "Invalid shared graph")
    primary = criteria["D_thr"]
    graph_hash = next(item["sha256"] for item in metadata["artifacts"] if item["name"] == "graph.npz")
    ours, ref = (read_arrays(paths[name]) for name in ("ours.npz", "reference.npz"))
    ref_meta, ours_meta = metadata["reference"], metadata["ours"]
    require(ours["D_thr"].item() == ours_meta["D_thr"] == ref_meta["D_thr_effective"] == primary and
            ref["alpha"].item() == ref_meta["alpha"] == criteria["alpha"] and
            ref["maxk"].item() == ref_meta["maxk"] == K + 1 and ours_meta["k_max"] == K,
            "Run configuration differs from frozen criteria")
    require(ours_meta["graph_identity_preserved"] and ours_meta["dataset_reload_equal"] and
            ours_meta["source_sha256"] == metadata["graph"]["source_sha256"], "Project provenance mismatch")
    require(ours["graph_sha256"].item() == ref["graph_sha256"].item() == graph_hash, "Run graph hash mismatch")
    mandatory = {
        "M1" if full else "M1-S": array_sha256(dataset) == array_sha256(X) and
        all(metadata["dataset"][key] == value for key, value in dataset_meta.items()) and
        N == criteria["M1" if full else "M1-S"]["n"],
        "M2": bool(ref["graph_equal"].item()) and ref["distance_sha256"].item() == array_sha256(graph.distances)
        and ref["index_sha256"].item() == array_sha256(graph.indices),
        "M3": (ours["d_hex"].item() == float(ours["d"].item()).hex() ==
               ref["d_hex"].item() == float(ref["d"].item()).hex() == d.hex()),
    }
    m4 = criteria["M4"]
    mandatory["M4"] = verify_solver_output(ours, N, K) and np.all(
        (ours["grad_resid"] >= 0) & (ours["grad_resid"] <= m4["max_grad_resid"])
    )
    secondary_changes = None
    if "ours_default_thr.npz" in paths:
        secondary = read_arrays(paths["ours_default_thr.npz"])
        require(secondary["graph_sha256"].item() == graph_hash and secondary["d_hex"].item() ==
                float(secondary["d"].item()).hex() == d.hex() and
                secondary["D_thr"].item() == criteria["default_D_thr"], "Secondary run configuration mismatch")
        require(verify_solver_output(secondary, N, K) and
                np.all((secondary["grad_resid"] >= 0) & (secondary["grad_resid"] <= m4["max_grad_resid"])),
                "Secondary project solver failed its output checks")
        secondary_changes = np.flatnonzero(secondary["k_hat"] != ours["k_hat"]).tolist()

    for name in ("kstar", "log_den", "log_den_err"):
        require(ref[name].shape == (N,) and np.isfinite(ref[name]).all(), f"Invalid reference {name}")
    require(ref["kstar"].dtype == np.int64 and np.all((3 <= ref["kstar"]) & (ref["kstar"] <= K)),
            "Out-of-range reference kstar")
    require(mandatory["M4"], "M4 failed: invalid production solver output")
    k_ours, k_ref = ours["k_hat"], ref["kstar"]
    k_diff = k_ours - k_ref
    equal = k_diff == 0
    require(equal.any(), "No equal-k_hat points for required comparisons")
    log_n = math.log(N)
    raw = ref["log_den"] - ours["log_rho"]
    aligned = ref["log_den"] + log_n
    delta = aligned - ours["log_rho"]
    absolute = np.abs(delta)
    scaled = absolute / ours["log_rho_err"]
    epsilon_error = float(np.max(np.abs(ours["log_rho_err"][equal] - ref["log_den_err"][equal])))
    offset_err = abs(float(np.median(raw[equal])) + log_n)
    mandatory["M5"] = offset_err <= criteria["M5"]["max_abs_median_offset_error"]

    log_omega = d / 2 * math.log(math.pi) - gammaln(1 + d / 2)
    gaps = np.full(N, np.nan)
    thresholds = np.full(N, np.nan)
    reconstructed_tau = np.empty(N)
    residual_disagreement = np.empty(N)
    independent_gradient = np.empty(N)
    for i, k in enumerate(k_ours):
        shells = independent_shells(graph.distances[i, :k], d, log_omega)
        h, reconstructed_tau[i], independent_gradient[i] = audit_fit(shells, ours["log_rho"][i], ours["a"][i], m4)
        residual_disagreement[i] = abs(h - ours["h"][i])
        if equal[i]:
            gaps[i], likelihood = likelihood_gap(shells, ours["log_rho"][i], ours["a"][i], aligned[i])
            thresholds[i] = criteria["M6"]["likelihood_tolerance_multiplier"] * (1 + abs(likelihood))
    mandatory["M4"] = (
        np.allclose(ours["tau"], reconstructed_tau, rtol=1e-10, atol=0) and
        np.all(residual_disagreement <= reconstructed_tau) and
        np.all(independent_gradient <= m4["max_grad_resid"])
    )
    bad_gaps = (~np.isfinite(gaps[equal])) | (gaps[equal] < -thresholds[equal])
    mandatory["M6"] = not bad_gaps.any()

    t1 = criteria["T1"]
    mismatch_rows = {}
    unexplained = []
    threshold_cases = True
    for i in np.flatnonzero(~equal):
        deciding = int(min(k_ours[i], k_ref[i]) + 1)
        other = int(max(k_ours[i], k_ref[i]) + 1)
        statistic, direct = decision_statistics(graph, i, deciding, d, log_omega)
        margin = abs(statistic - primary)
        boundary = abs(k_diff[i]) == t1["max_abs_delta_k"] and margin <= t1["max_relative_threshold_gap"] * primary
        threshold_cases &= boundary
        report = investigations.get("unequal_khat", {}).get(str(i), {})
        documented = report.get("status")
        explanation = report.get("explanation")
        decision_flip = ((statistic >= primary) == (k_ours[i] < k_ref[i]) and
                         (direct > primary) == (k_ref[i] < k_ours[i]))
        if boundary and decision_flip:
            status = "explained-threshold"
            explanation = "The stable and direct LRT forms give the observed decisions at the frozen threshold."
        elif explanation and documented in ("explained-threshold", "explained-other"):
            status = documented
        else:
            status = "under investigation"
            unexplained.append(int(i))
        mismatch_rows[i] = {
            "deciding_k": deciding, "D_at_decision": statistic, "D_direct_at_decision": direct, "D_gap": margin,
            "other_deciding_k": other if other <= K else None,
            "D_at_other_decision": decision_statistics(graph, i, other, d, log_omega)[0] if other <= K else None,
            "investigation_status": status, "investigation_explanation": explanation,
        }

    abs_stats = distribution(absolute[equal])
    scaled_stats = distribution(scaled[equal])
    t3 = criteria["T3"]
    tolerance = {
        "T1": float(equal.mean()) >= t1["min_agreement"] and len(mismatch_rows) <= t1["max_mismatches"]
        and threshold_cases and len(unexplained) == t1["unexplained"],
        "T2": epsilon_error <= criteria["T2"]["max_epsilon_difference"],
        "T3": abs_stats["p50"] <= t3["median"] and all(abs_stats[key] <= t3[key] for key in ("p99", "rmse", "max")),
        "T4": scaled_stats["max"] <= criteria["T4"]["max_abs_diff_over_epsilon"],
    }
    rho_rank = np.log(graph.distances[np.arange(N), k_ours - 1])
    correlations = {"log_rho_ours_vs_reference": correlation(ours["log_rho"][equal], aligned[equal]),
                    **{name: correlation(delta[equal], values[equal]) for name, values in
                       (("delta_vs_a", ours["a"]), ("delta_vs_k_hat", k_ours), ("delta_vs_log_radius", rho_rank))}}
    flags = [key for key, value in correlations.items() if key.startswith("delta_vs_") and value is not None
             and abs(value) > criteria["RQ"]["max_abs_diagnostic_spearman"]]
    flags.extend(investigations.get("diagnostic_flags", []))
    outcome, failures, violations = classify(mandatory, tolerance, investigations, flags, unexplained)
    review = investigations.get("review", {})
    resolution = None
    if outcome == "REVIEW_REQUIRED":
        resolution = "pending"
        if review.get("resolution") == "accepted_by_student":
            require(bool(review.get("reviewer") and review.get("explanation")),
                    "Record the student reviewer and explanation before accepting the review")
            resolution = "accepted_by_student"
    elif outcome == "FAIL" and any(investigations.get("ours_caused", {}).get(key) for key in violations):
        resolution = "reclassified_FAIL"
    top = np.flatnonzero(equal)
    top = top[np.argsort(-absolute[top], kind="stable")[:20]]
    top_set = set(top)
    rows = []
    factor = criteria["RQ"]["early_stopping_factor"]
    for i in range(N):
        ratio = None
        if i in top_set and absolute[i] > 0 and np.isfinite(gaps[i]):
            ratio = float(2 * ours["log_rho_err"][i]**2 * gaps[i] / absolute[i]**2)
        rows.append({
            "i": i, "khat_ours": k_ours[i], "khat_ref": k_ref[i], "khat_equal": bool(equal[i]),
            "log_rho_ours": ours["log_rho"][i], "log_den_ref_raw": ref["log_den"][i],
            "log_den_ref_aligned": aligned[i], "abs_diff_aligned": absolute[i], "diff_over_eps": scaled[i],
            "eps_ours": ours["log_rho_err"][i], "eps_ref": ref["log_den_err"][i], "a_ours": ours["a"][i],
            "n_iter": ours["n_iter"][i], "h": ours["h"][i], "tau": ours["tau"][i],
            "err_bound": ours["err_bound"][i], "grad_resid": ours["grad_resid"][i],
            "dL_gap": gaps[i] if equal[i] and np.isfinite(gaps[i]) else None,
            "censored_ours": bool(k_ours[i] == K), "censored_ref": bool(k_ref[i] == K),
            "D_at_decision": None, "D_direct_at_decision": None, "D_gap": None,
            "deciding_k": None, "other_deciding_k": None,
            "D_at_other_decision": None, "investigation_status": "equal-k outlier" if i in top_set else "",
            "investigation_explanation": None, "early_stopping_ratio": ratio,
            "consistent_with_reference_early_stopping": None if ratio is None else
            bool(1 / factor <= ratio <= factor and mandatory["M6"]),
            **mismatch_rows.get(i, {}),
        })
    gap_values = gaps[equal & np.isfinite(gaps)]
    statuses = {key: "PASS" if passed else "FAIL" for key, passed in (mandatory | tolerance).items()}
    statuses.update({"R1": "DOCUMENTED", "RQ": "OPEN" if outcome == "REVIEW_REQUIRED" else "CLEAR",
                     "F": "TRIGGERED" if outcome == "FAIL" else "CLEAR"})
    keys, counts = np.unique(k_diff, return_counts=True)
    summary = {
        "outcome": outcome, "mode": criteria["mode"], "criteria_sha256": metadata["criteria"]["sha256"],
        "review_resolution": resolution,
        "criteria_status": statuses, "mandatory_failures": failures, "tolerance_violations": violations,
        "investigations": investigations, "unexplained_points": unexplained, "diagnostic_flags": flags,
        "n": N, "k_hat_agreement": float(equal.mean()), "unequal_k_hat_count": len(mismatch_rows),
        "k_hat_difference_histogram_ours_minus_reference": dict(zip(map(str, keys), map(int, counts))),
        "censored_fraction": {"ours": float(np.mean(k_ours == K)), "reference": float(np.mean(k_ref == K))},
        "raw_reference_minus_ours": {"mean": float(raw[equal].mean()), "median": float(np.median(raw[equal])),
                                     "expected_offset": -log_n, "absolute_offset_error": offset_err},
        "aligned_reference_minus_ours": {"mean": float(delta[equal].mean()), "median": float(np.median(delta[equal])),
                                         "absolute_nats": abs_stats, "absolute_over_epsilon": scaled_stats},
        "max_epsilon_difference": epsilon_error, "spearman": correlations,
        "likelihood_gap": {"min": float(gap_values.min()) if gap_values.size else None,
                           "below_negative_tolerance": int(bad_gaps.sum()),
                           **(distribution(gap_values) if gap_values.size else {})},
        "m4": {"tau_reconstructed_points": N, "max_tau_difference": float(np.max(abs(reconstructed_tau - ours["tau"]))),
               "max_independent_gradient": float(np.max(independent_gradient)),
               "max_saved_gradient": float(ours["grad_resid"].max()),
               "max_abs_h_over_tau": float(np.max(abs(ours["h"]) / ours["tau"])),
               "max_iterations": int(ours["n_iter"].max())},
        "default_threshold_changed_indices": secondary_changes, "reference_warnings": ref["warnings"].tolist(),
        "top_20_outlier_indices": top.tolist(),
    }
    return summary, rows, [rows[i] for i in mismatch_rows] + [rows[i] for i in top]


def main():
    parser = artifact_parser(__doc__)
    parser.add_argument("--verify-only", action="store_true", help="Check manifest and evidence hashes")
    parser.add_argument("--data-dir", type=Path, help="Override the downloaded dataset cache location")
    parser.add_argument("--investigations", type=Path, help="JSON with attributed discrepancies and review notes")
    args = parser.parse_args()
    artifacts, evidence = locate(args)
    data_dir = args.data_dir or ROOT / "data" / "raw"
    with stage(evidence, "verify" if args.verify_only else "compare") as started:
        meta_path = evidence / "metadata.json"
        summary_path = evidence / "summary.json"
        criteria_hash = None
        try:
            metadata = read_json(meta_path)
            criteria = read_criteria(evidence, metadata)
            criteria_hash = metadata["criteria"]["sha256"]
            paths = verify_manifest(artifacts, evidence, metadata, criteria, completed=args.verify_only)
            if args.verify_only:
                print(f"Verified {len(paths)} artifacts, environment freeze, criteria and comparison evidence")
                return
            investigations = read_json(args.investigations) if args.investigations else {}
            summary, rows, discrepancies = compare(paths, metadata, criteria, data_dir, investigations)
            per_point = artifacts / "per_point.csv"
            csv_path = evidence / "unequal_khat_and_outliers.csv"
            write_csv(per_point, rows, list(rows[0]))
            write_csv(csv_path, discrepancies, list(rows[0]))
            summary["evidence_csv_sha256"] = sha256(csv_path)
            write_json(summary_path, summary)
            record_step(metadata, "compare", started, per_point)
            metadata["summary_sha256"] = sha256(summary_path)
            write_json(meta_path, metadata)
        except Exception as exc:
            if not args.verify_only:
                write_json(summary_path, {
                    "outcome": "FAIL", "review_resolution": None, "criteria_sha256": criteria_hash,
                    "error": f"{type(exc).__name__}: {exc}",
                })
            raise
        LOG.info("Outcome %s", summary["outcome"])
        print(summary["outcome"])
        if summary["outcome"] == "FAIL":
            raise SystemExit(1)


if __name__ == "__main__":
    main()
