#!/usr/bin/env python
"""Run GLTR Top-R Phase-Profile CUSUM on collected LLM-agent episodes.

Two backends:
  --backend upstream : import src.* from a local clone of
                       Bradley-Zhu/mon-multagent (recommended for the paper).
  --backend vendored : use the trimmed copy in scripts/_gltr_vendored.py.

Inputs:
  --episodes-dir   directory written by collect_episodes.py
                   (r.npy, y.npy, meta.json)
  --tau            change-point used to split Phase I vs Phase II.
                   Defaults to meta.json's tau; in-control runs (tau=0)
                   need an explicit --in-control-frac instead.

Outputs:
  metrics.csv, summary.json, cusum_curves.png inside --output-dir.
"""

import argparse
import json
import os
import sys
from typing import Any, Dict, List

import numpy as np
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)


def _load(episodes_dir: str):
    r = np.load(os.path.join(episodes_dir, "r.npy"))
    y = np.load(os.path.join(episodes_dir, "y.npy"))
    with open(os.path.join(episodes_dir, "meta.json"), "r") as h:
        meta = json.load(h)
    return r, y, meta


def _split(r: np.ndarray, y: np.ndarray, tau: int, in_control_frac: float = 0.5):
    if tau > 0:
        return (r[:tau], y[:tau]), (r[tau:], y[tau:])
    cut = int(in_control_frac * len(r))
    return (r[:cut], y[:cut]), (r[cut:], y[cut:])


def _top_r_pairs(q_episode: np.ndarray, top_r: int) -> List[tuple]:
    """Return the Top-R (phase_idx, module_idx) pairs by surprise.

    ``q_episode`` has shape (S, K). Pairs are 0-indexed internally; we
    later map them to (loop_number, module_name) for reporting and
    against-truth comparison.
    """
    flat = q_episode.flatten()
    if top_r >= flat.size:
        idx = np.argsort(-flat)
    else:
        idx = np.argpartition(-flat, top_r)[:top_r]
        idx = idx[np.argsort(-flat[idx])]
    S, K = q_episode.shape
    return [(int(i // K), int(i % K)) for i in idx]


def _pair_pr(pred_pairs: List[tuple],
             nodes: List[str],
             affected_modules: List[str],
             affected_loops: List[int]) -> Dict[str, float]:
    """Pair-level precision / recall / F1 at alarm.

    ``pred_pairs`` is a list of (phase_idx_0based, module_idx_0based).
    Ground truth = affected_modules x affected_loops; "affected_loops"
    in meta.json is 1-indexed.
    """
    if not affected_modules or not affected_loops:
        return {"pair_precision": float("nan"),
                "pair_recall":    float("nan"),
                "pair_f1":        float("nan")}

    affected_set = {(loop - 1, nodes.index(m))
                    for m in affected_modules if m in nodes
                    for loop in affected_loops}
    pred_set = set(pred_pairs)
    tp = len(pred_set & affected_set)
    p = tp / max(len(pred_set), 1)
    r = tp / max(len(affected_set), 1)
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return {"pair_precision": float(p),
            "pair_recall":    float(r),
            "pair_f1":        float(f1)}


def _module_pr(pred_pairs: List[tuple],
               nodes: List[str],
               affected_modules: List[str]) -> Dict[str, float]:
    """Module-level P/R/F1 — phase dimension collapsed."""
    if not affected_modules:
        return {"module_precision": float("nan"),
                "module_recall":    float("nan"),
                "module_f1":        float("nan")}
    pred_modules = {nodes[k] for (_, k) in pred_pairs}
    affected_set = set(affected_modules)
    tp = len(pred_modules & affected_set)
    p = tp / max(len(pred_modules), 1)
    r = tp / max(len(affected_set), 1)
    f1 = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return {"module_precision": float(p),
            "module_recall":    float(r),
            "module_f1":        float(f1)}


def _arl0_estimate(train_scores: np.ndarray, threshold: float, k_ref: float,
                   cusum_path_fn, first_alarm_fn,
                   bootstrap_runs: int = 1000, run_length: int = 500,
                   seed: int = 1) -> Dict[str, float]:
    """Estimate in-control ARL_0 by bootstrapping Phase-I score sequences.

    For each bootstrap sample, run CUSUM at ``threshold``; if it ever
    crosses, record the first crossing time. ARL_0 ≈ mean run length
    until first alarm; if many bootstraps don't alarm within
    ``run_length``, those are right-censored at ``run_length`` (we
    report both the censored mean and the censoring fraction).
    """
    rng = np.random.RandomState(seed)
    values = np.asarray(train_scores, dtype=float)
    run_lengths = np.zeros(bootstrap_runs, dtype=float)
    censored = 0
    for b in range(bootstrap_runs):
        sample = values[rng.randint(0, len(values), size=run_length)]
        path = cusum_path_fn(sample, k_ref)
        alarm = first_alarm_fn(path, threshold)
        if alarm is None:
            run_lengths[b] = run_length
            censored += 1
        else:
            run_lengths[b] = alarm + 1
    return {
        "arl0_mean":         float(run_lengths.mean()),
        "arl0_median":       float(np.median(run_lengths)),
        "arl0_censor_frac":  float(censored / bootstrap_runs),
        "arl0_run_length":   int(run_length),
    }


def _run_upstream(phase1, phase2, meta, output_dir, top_r, lambda_y, k_ref, seed,
                  upstream_root: str, arl0_runs: int, arl0_length: int):
    sys.path.insert(0, upstream_root)
    from src.gltr_monitor import (calibrate_threshold, compute_method_scores,
                                  cusum_path, first_alarm)
    from src.model_fit import (fit_in_control_model,
                               score_final_surprise,
                               score_intermediate_surprise)
    from src.utils_graph import default_candidate_regions, region_names
    from src.evaluation import detection_metrics, jaccard_similarity, localization_hit

    nodes = meta["module_names"]
    edges = [tuple(e) for e in meta["agent_edges"]]
    n_loops = int(meta.get("n_loops", phase2[0].shape[1]))

    r1, y1 = phase1
    r2, y2 = phase2

    regions = default_candidate_regions(nodes, edges, include_full=True)
    region_labels = region_names(regions, nodes)

    model = fit_in_control_model(r1, y1, nodes, edges, ridge=1e-3)
    q_train = score_intermediate_surprise(model, r1)
    ysurp_train = score_final_surprise(model, r1, y1)
    q_eval = score_intermediate_surprise(model, r2)
    ysurp_eval = score_final_surprise(model, r2, y2)

    train_scores, _ = compute_method_scores(q_train, ysurp_train, q_train, ysurp_train,
                                            regions, top_r=top_r, lambda_y=lambda_y)
    eval_scores, localization = compute_method_scores(q_train, ysurp_train,
                                                      q_eval, ysurp_eval,
                                                      regions, top_r=top_r,
                                                      lambda_y=lambda_y)

    affected_modules = meta.get("affected_modules", []) or []
    affected_loops = list(meta.get("affected_loops", [])) or list(range(1, n_loops + 1))
    tau_local = meta.get("tau", 0)
    tau_in_phase2 = 0 if tau_local > 0 else int(0.5 * len(r2))

    rows: List[Dict[str, Any]] = []
    paths: Dict[str, np.ndarray] = {}
    for method, scores in sorted(eval_scores.items()):
        thr = calibrate_threshold(train_scores[method], k_ref=k_ref,
                                  target_quantile=0.99, bootstrap_runs=200,
                                  run_length=len(scores), seed=seed)
        path = cusum_path(scores, k_ref)
        alarm = first_alarm(path, thr)
        det = detection_metrics(alarm, tau_in_phase2, len(scores))
        row = {"method": method, "threshold": thr, "k_ref": k_ref, **det}

        # Region-level localization (existing).
        if alarm is not None and method.startswith("GLTR"):
            region = region_labels[int(localization["best_region_idx"][alarm])]
            row["alarm_region"] = ",".join(region)
            row["localization_hit"] = localization_hit(region, affected_modules)
            row["localization_jaccard"] = jaccard_similarity(region, affected_modules)

        # Pair-level + module-level localization (new). Only meaningful
        # for state-driven methods; outcome_only / global_profile are
        # localization-agnostic so we leave them NaN.
        if method.startswith("GLTR") or method in ("topR_no_graph", "graph_local_full_sum"):
            episode_for_pairs = alarm if alarm is not None else int(np.argmax(path))
            pred_pairs = _top_r_pairs(q_eval[episode_for_pairs], top_r)
            row.update(_pair_pr(pred_pairs, nodes, affected_modules, affected_loops))
            row.update(_module_pr(pred_pairs, nodes, affected_modules))
            row["pair_episode"] = int(episode_for_pairs)

        # In-control ARL_0 estimate from Phase-I bootstrap (new).
        arl0 = _arl0_estimate(train_scores[method], thr, k_ref,
                              cusum_path, first_alarm,
                              bootstrap_runs=arl0_runs,
                              run_length=arl0_length,
                              seed=seed + 101)
        row.update(arl0)

        rows.append(row)
        paths[method] = path

    return rows, paths, regions, region_labels, localization


def _save_outputs(rows, paths, output_dir, tau_in_phase2):
    import csv
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(output_dir, exist_ok=True)
    fieldnames = sorted({k for row in rows for k in row.keys()})
    with open(os.path.join(output_dir, "metrics.csv"), "w", newline="") as h:
        w = csv.DictWriter(h, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)

    show = ["GLTR_joint_max", "GLTR_state_only", "outcome_only", "global_profile"]
    plt.figure(figsize=(9, 4.8))
    for name in show:
        if name in paths:
            plt.plot(paths[name], label=name, linewidth=1.6)
    plt.axvline(tau_in_phase2, color="black", ls="--", lw=1.0, label="change point")
    plt.xlabel("Phase II episode")
    plt.ylabel("CUSUM")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, "cusum_curves.png"), dpi=160)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes-dir", required=True)
    ap.add_argument("--output-dir", required=True)
    # When this script lives inside the mon-multagent repo at
    # ``llm_case_study/scripts/run_monitor.py``, the upstream monitor is two
    # levels up. Override via ``MON_MULTAGENT_ROOT`` for stand-alone checkouts.
    _default_upstream = os.environ.get(
        "MON_MULTAGENT_ROOT",
        os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
    )
    ap.add_argument("--upstream-root", default=_default_upstream,
                    help="Path to a clone of Bradley-Zhu/mon-multagent.")
    ap.add_argument("--top-r", type=int, default=2)
    ap.add_argument("--lambda-y", type=float, default=1.0)
    ap.add_argument("--k-ref", type=float, default=0.5)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--in-control-frac", type=float, default=0.5,
                    help="If meta.tau==0, use this fraction as Phase I.")
    ap.add_argument("--arl0-runs", type=int, default=1000,
                    help="Bootstrap runs for ARL_0 estimation.")
    ap.add_argument("--arl0-length", type=int, default=500,
                    help="Length of each ARL_0 bootstrap sequence.")
    args = ap.parse_args()

    r, y, meta = _load(args.episodes_dir)
    tau = meta.get("tau", 0)
    phase1, phase2 = _split(r, y, tau, args.in_control_frac)
    print(f"Phase I: {phase1[0].shape}, Phase II: {phase2[0].shape}, tau={tau}")

    if not os.path.exists(os.path.join(args.upstream_root, "src", "gltr_monitor.py")):
        raise SystemExit(
            f"Could not find mon-multagent at {args.upstream_root}. "
            "git clone https://github.com/Bradley-Zhu/mon-multagent then set "
            "--upstream-root or $MON_MULTAGENT_ROOT."
        )

    rows, paths, regions, region_labels, localization = _run_upstream(
        phase1, phase2, meta, args.output_dir,
        top_r=args.top_r, lambda_y=args.lambda_y, k_ref=args.k_ref, seed=args.seed,
        upstream_root=args.upstream_root,
        arl0_runs=args.arl0_runs, arl0_length=args.arl0_length,
    )
    tau_in_phase2 = 0 if tau > 0 else int(args.in_control_frac * len(r))
    _save_outputs(rows, paths, args.output_dir, tau_in_phase2)

    summary = {
        "episodes_dir": args.episodes_dir,
        "n_phase1": int(len(phase1[0])),
        "n_phase2": int(len(phase2[0])),
        "tau": int(tau),
        "tau_in_phase2": int(tau_in_phase2),
        "module_names": meta["module_names"],
        "agent_edges": meta["agent_edges"],
        "affected_modules": meta.get("affected_modules", []),
        "regions": region_labels,
    }
    with open(os.path.join(args.output_dir, "summary.json"), "w") as h:
        json.dump(summary, h, indent=2, default=str)
    print(f"wrote metrics + plots to {args.output_dir}")


if __name__ == "__main__":
    main()
