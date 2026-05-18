#!/usr/bin/env python
"""Aggregate per-run GLTR metrics into experiment summaries."""

import argparse
import csv
import os
import statistics


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--roots", nargs="+", required=True, help="Experiment output roots.")
    parser.add_argument("--output-dir", required=True, help="Directory for summary CSV files.")
    return parser.parse_args()


def read_csv(path):
    with open(path, "r", newline="") as handle:
        return list(csv.DictReader(handle))


def find_metrics(root):
    for dirpath, _, filenames in os.walk(root):
        if "metrics.csv" in filenames:
            yield os.path.join(dirpath, "metrics.csv")


def parse_context(path):
    parts = path.split(os.sep)
    seed = None
    scenario = None
    experiment = None
    for idx, part in enumerate(parts):
        if part.startswith("seed_"):
            seed = int(part.split("_", 1)[1])
            if idx > 0:
                scenario = parts[idx - 1]
        if part in ("sem_dgp", "semi_structural_supply_chain"):
            experiment = part
    return experiment, scenario, seed


def as_bool(value):
    if value in (True, "True", "true", "1", 1):
        return True
    if value in (False, "False", "false", "0", 0):
        return False
    return None


def as_float(value):
    if value in (None, ""):
        return None
    return float(value)


def mean(values):
    values = [value for value in values if value is not None]
    if not values:
        return ""
    return sum(values) / len(values)


def median(values):
    values = [value for value in values if value is not None]
    if not values:
        return ""
    return statistics.median(values)


def main():
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    rows = []
    for root in args.roots:
        for path in find_metrics(root):
            experiment, scenario, seed = parse_context(path)
            for row in read_csv(path):
                row = dict(row)
                row["experiment"] = experiment
                row["scenario"] = scenario
                row["seed"] = seed
                row["metrics_path"] = path
                rows.append(row)

    run_path = os.path.join(args.output_dir, "all_run_metrics.csv")
    fieldnames = [
        "experiment", "scenario", "seed", "method", "threshold", "k_ref",
        "alarm_index", "detected", "false_alarm", "detection_delay",
        "localization_hit", "localization_jaccard", "alarm_region",
        "alarm_G_X", "alarm_G_Y", "dominant_evidence", "metrics_path",
    ]
    with open(run_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in fieldnames})

    groups = {}
    for row in rows:
        key = (row["experiment"], row["scenario"], row["method"])
        groups.setdefault(key, []).append(row)

    summary_rows = []
    for (experiment, scenario, method), group in sorted(groups.items()):
        detected = [as_bool(row.get("detected")) for row in group]
        false_alarm = [as_bool(row.get("false_alarm")) for row in group]
        loc_hit = [as_bool(row.get("localization_hit")) for row in group]
        dominant = [row.get("dominant_evidence") for row in group if row.get("dominant_evidence")]
        summary_rows.append({
            "experiment": experiment,
            "scenario": scenario,
            "method": method,
            "n_runs": len(group),
            "detection_rate": mean([float(x) for x in detected if x is not None]),
            "false_alarm_rate": mean([float(x) for x in false_alarm if x is not None]),
            "mean_detection_delay": mean([as_float(row.get("detection_delay")) for row in group]),
            "median_detection_delay": median([as_float(row.get("detection_delay")) for row in group]),
            "localization_hit_rate": mean([float(x) for x in loc_hit if x is not None]),
            "mean_localization_jaccard": mean(
                [as_float(row.get("localization_jaccard")) for row in group]
            ),
            "state_dominant_rate": mean([1.0 if x == "state" else 0.0 for x in dominant]),
            "performance_dominant_rate": mean([1.0 if x == "performance" else 0.0 for x in dominant]),
        })

    summary_path = os.path.join(args.output_dir, "scenario_method_summary.csv")
    summary_fields = [
        "experiment", "scenario", "method", "n_runs", "detection_rate",
        "false_alarm_rate", "mean_detection_delay", "median_detection_delay",
        "localization_hit_rate", "mean_localization_jaccard",
        "state_dominant_rate", "performance_dominant_rate",
    ]
    with open(summary_path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields)
        writer.writeheader()
        for row in summary_rows:
            writer.writerow(row)

    print("Wrote {}".format(run_path))
    print("Wrote {}".format(summary_path))
    print("Aggregated {} run-method rows".format(len(rows)))


if __name__ == "__main__":
    main()
