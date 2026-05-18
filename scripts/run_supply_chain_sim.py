#!/usr/bin/env python
"""Run GLTR state-performance monitoring experiments."""

import argparse
import csv
import os
import platform
import sys
from datetime import datetime

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.data_supply_chain import make_supply_chain_dataset
from src.evaluation import detection_metrics, jaccard_similarity, localization_hit
from src.gltr_monitor import (
    calibrate_threshold,
    compute_method_scores,
    cusum_path,
    first_alarm,
)
from src.io_utils import copy_config, ensure_dir, load_config, write_json
from src.model_fit import (
    fit_in_control_model,
    score_final_surprise,
    score_intermediate_surprise,
)
from src.sem_dgp import make_sem_dataset
from src.utils_graph import default_candidate_regions, region_names


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    parser.add_argument("--output-dir", default=None, help="Override output directory.")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    parser.add_argument("--scenario", default=None, help="Override scenario.")
    parser.add_argument("--experiment", default=None, help="Override experiment name.")
    return parser.parse_args()


def top_pairs(q_one_episode, nodes, phases, top_r):
    flat = []
    for s_idx, phase in enumerate(phases):
        for i, node in enumerate(nodes):
            flat.append((float(q_one_episode[s_idx, i]), node, phase))
    flat.sort(reverse=True)
    return [
        {"node": node, "phase": phase, "q": value}
        for value, node, phase in flat[: int(top_r)]
    ]


def plot_cusum(paths, tau, output_path):
    plt.figure(figsize=(9, 4.8))
    for method, path in paths.items():
        plt.plot(np.arange(len(path)), path, label=method, linewidth=1.8)
    plt.axvline(tau, color="black", linestyle="--", linewidth=1.0, label="change point")
    plt.xlabel("Phase II episode")
    plt.ylabel("CUSUM")
    plt.legend(loc="best", fontsize=8)
    plt.tight_layout()
    plt.savefig(output_path, dpi=160)
    plt.close()


def write_metrics_csv(path, rows):
    fieldnames = [
        "method",
        "threshold",
        "k_ref",
        "alarm_index",
        "detected",
        "false_alarm",
        "detection_delay",
        "localization_hit",
        "localization_jaccard",
        "alarm_region",
        "alarm_G_X",
        "alarm_G_Y",
        "dominant_evidence",
    ]
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main():
    args = parse_args()
    config = load_config(args.config)
    if args.seed is not None:
        config["seed"] = args.seed
    if args.scenario is not None:
        config["scenario"] = args.scenario
    if args.experiment is not None:
        config["experiment"] = args.experiment

    experiment = config.get("experiment", "semi_structural_supply_chain")
    output_dir = args.output_dir or config.get("output_dir", "outputs/{}/smoke".format(experiment))
    output_dir = os.path.abspath(output_dir)
    ensure_dir(output_dir)
    copy_config(args.config, output_dir)

    if experiment == "sem_dgp":
        dataset = make_sem_dataset(config)
    elif experiment in ("semi_structural_supply_chain", "supply_chain"):
        dataset = make_supply_chain_dataset(config)
    else:
        raise ValueError("Unknown experiment: {}".format(experiment))
    metadata = dataset["metadata"]
    nodes = metadata["nodes"]
    edges = [tuple(edge) for edge in metadata["edges"]]
    phases = metadata["phases"]
    tau = int(metadata["tau"])

    regions = default_candidate_regions(
        nodes,
        edges,
        include_full=bool(config.get("include_full_region", True)),
    )
    region_labels = region_names(regions, nodes)

    model = fit_in_control_model(
        dataset["phase1"]["r"],
        dataset["phase1"]["y"],
        nodes,
        edges,
        ridge=float(config.get("ridge", 1e-3)),
    )

    q_train = score_intermediate_surprise(model, dataset["phase1"]["r"])
    ysurp_train = score_final_surprise(model, dataset["phase1"]["r"], dataset["phase1"]["y"])
    q_eval = score_intermediate_surprise(model, dataset["phase2"]["r"])
    ysurp_eval = score_final_surprise(model, dataset["phase2"]["r"], dataset["phase2"]["y"])

    top_r = int(config.get("top_r", 2))
    lambda_y = float(config.get("lambda_y", 1.0))
    train_scores, _ = compute_method_scores(
        q_train, ysurp_train, q_train, ysurp_train, regions, top_r=top_r, lambda_y=lambda_y
    )
    eval_scores, localization = compute_method_scores(
        q_train, ysurp_train, q_eval, ysurp_eval, regions, top_r=top_r, lambda_y=lambda_y
    )

    k_ref = float(config.get("k_ref", 0.5))
    target_quantile = float(config.get("threshold_quantile", 0.99))
    bootstrap_runs = int(config.get("bootstrap_runs", 200))
    plot_methods = config.get(
        "plot_methods", ["GLTR_joint_max", "GLTR_state_only", "outcome_only", "global_profile"]
    )

    metrics_rows = []
    paths = {}
    diagnostics = {}
    affected_region = metadata.get("affected_region", [])

    for method, scores in sorted(eval_scores.items()):
        threshold = calibrate_threshold(
            train_scores[method],
            k_ref=k_ref,
            target_quantile=target_quantile,
            bootstrap_runs=bootstrap_runs,
            run_length=len(scores),
            seed=int(config.get("seed", 1)) + 17,
        )
        path = cusum_path(scores, k_ref)
        alarm = first_alarm(path, threshold)
        det = detection_metrics(alarm, tau, len(scores))

        alarm_region = None
        loc_hit = None
        loc_jaccard = None
        alarm_g_x = None
        alarm_g_y = None
        dominant = None
        if alarm is not None:
            alarm_g_x = float(localization["G_X"][alarm])
            alarm_g_y = float(localization["G_Y"][alarm])
            dominant = str(localization["dominant_evidence"][alarm])

        if alarm is not None and method in ("GLTR_joint_max", "GLTR_state_only", "GLTR_sum", "GLTR_weighted"):
            region = region_labels[int(localization["best_region_idx"][alarm])]
            alarm_region = ",".join(region)
            loc_hit = localization_hit(region, affected_region)
            loc_jaccard = jaccard_similarity(region, affected_region)

        row = {
            "method": method,
            "threshold": threshold,
            "k_ref": k_ref,
            "alarm_region": alarm_region,
            "localization_hit": loc_hit,
            "localization_jaccard": loc_jaccard,
            "alarm_G_X": alarm_g_x,
            "alarm_G_Y": alarm_g_y,
            "dominant_evidence": dominant,
        }
        row.update(det)
        metrics_rows.append(row)

        if method in plot_methods:
            paths[method] = path

        diagnostics[method] = {
            "threshold": threshold,
            "max_cusum": float(path.max()),
            "alarm_index": alarm,
        }

    write_metrics_csv(os.path.join(output_dir, "metrics.csv"), metrics_rows)

    if paths:
        plot_cusum(paths, tau, os.path.join(output_dir, "cusum_curves.png"))

    primary_method = "GLTR_joint_max"
    alarm_for_pairs = diagnostics[primary_method]["alarm_index"]
    if alarm_for_pairs is None:
        alarm_for_pairs = int(np.argmax(cusum_path(eval_scores[primary_method], k_ref)))
    suspicious_pairs = top_pairs(localization["agent_phase_q"][alarm_for_pairs], nodes, phases, top_r)
    best_region = region_labels[int(localization["best_region_idx"][alarm_for_pairs])]

    np.savez_compressed(
        os.path.join(output_dir, "run_arrays.npz"),
        phase1_r=dataset["phase1"]["r"],
        phase1_y=dataset["phase1"]["y"],
        phase2_r=dataset["phase2"]["r"],
        phase2_y=dataset["phase2"]["y"],
        q_phase2=q_eval,
        ysurp_phase2=ysurp_eval,
        gltr_joint_scores=eval_scores[primary_method],
        g_x=localization["G_X"],
        g_y=localization["G_Y"],
    )

    summary = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "python": sys.version,
        "platform": platform.platform(),
        "config_path": os.path.abspath(args.config),
        "output_dir": output_dir,
        "metadata": metadata,
        "regions": region_labels,
        "diagnostics": diagnostics,
        "representative_episode": alarm_for_pairs,
        "representative_region": best_region,
        "representative_top_pairs": suspicious_pairs,
    }
    write_json(os.path.join(output_dir, "summary.json"), summary)

    print("Saved outputs to {}".format(output_dir))
    print("Metrics: {}".format(os.path.join(output_dir, "metrics.csv")))
    print("Summary: {}".format(os.path.join(output_dir, "summary.json")))


if __name__ == "__main__":
    main()
