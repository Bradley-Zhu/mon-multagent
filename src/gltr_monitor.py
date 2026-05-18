"""GLTR and baseline monitoring statistics."""

import numpy as np


def region_topr_scores(q, regions, top_r):
    """Compute Top-R regional sums for q with shape (n, S, K)."""
    n = q.shape[0]
    out = np.zeros((n, len(regions)), dtype=float)
    for m, region in enumerate(regions):
        values = q[:, :, list(region)].reshape(n, -1)
        r_eff = min(int(top_r), values.shape[1])
        if r_eff <= 0:
            raise ValueError("top_r must be positive")
        part = np.partition(values, -r_eff, axis=1)[:, -r_eff:]
        out[:, m] = part.sum(axis=1)
    return out


def standardize_by_phase1(train_values, values):
    mean = train_values.mean(axis=0)
    scale = train_values.std(axis=0, ddof=1)
    scale = np.maximum(scale, 1e-6)
    return (values - mean) / scale, mean, scale


def compute_method_scores(q_train, ysurp_train, q_eval, ysurp_eval, regions,
                          top_r=2, lambda_y=1.0):
    """Compute one-episode scores for joint state-performance monitoring."""
    n_eval = q_eval.shape[0]
    flat_train = q_train.reshape(q_train.shape[0], -1)
    flat_eval = q_eval.reshape(q_eval.shape[0], -1)

    region_train = region_topr_scores(q_train, regions, top_r)
    region_eval = region_topr_scores(q_eval, regions, top_r)
    region_z, _, _ = standardize_by_phase1(region_train, region_eval)
    gltr_only = region_z.max(axis=1)
    best_region_idx = region_z.argmax(axis=1)

    y_z, _, _ = standardize_by_phase1(ysurp_train[:, None], ysurp_eval[:, None])
    y_z = y_z[:, 0]

    global_train = flat_train.sum(axis=1)
    global_eval = flat_eval.sum(axis=1)
    global_z, _, _ = standardize_by_phase1(global_train[:, None], global_eval[:, None])
    global_z = global_z[:, 0]

    top_whole_train = np.partition(flat_train, -min(top_r, flat_train.shape[1]), axis=1)[
        :, -min(top_r, flat_train.shape[1]):
    ].sum(axis=1)
    top_whole_eval = np.partition(flat_eval, -min(top_r, flat_eval.shape[1]), axis=1)[
        :, -min(top_r, flat_eval.shape[1]):
    ].sum(axis=1)
    top_whole_z, _, _ = standardize_by_phase1(
        top_whole_train[:, None], top_whole_eval[:, None]
    )
    top_whole_z = top_whole_z[:, 0]

    full_region_train = region_topr_scores(q_train, regions, q_train.shape[1] * q_train.shape[2])
    full_region_eval = region_topr_scores(q_eval, regions, q_eval.shape[1] * q_eval.shape[2])
    full_region_z, _, _ = standardize_by_phase1(full_region_train, full_region_eval)
    graph_full_sum = full_region_z.max(axis=1)

    joint_max = np.maximum(gltr_only, y_z)
    joint_sum = gltr_only + y_z
    weighted = gltr_only + float(lambda_y) * y_z

    scores = {
        "GLTR_joint_max": joint_max,
        "GLTR_state_only": gltr_only,
        "outcome_only": y_z,
        "global_profile": global_z,
        "topR_no_graph": top_whole_z,
        "graph_local_full_sum": graph_full_sum,
        "GLTR_sum": joint_sum,
        "GLTR_weighted": weighted,
    }
    localization = {
        "best_region_idx": best_region_idx,
        "best_region_z": region_z[np.arange(n_eval), best_region_idx],
        "agent_phase_q": q_eval,
        "G_X": gltr_only,
        "G_Y": y_z,
        "dominant_evidence": dominant_evidence(gltr_only, y_z),
    }
    return scores, localization


def dominant_evidence(g_x, g_y, tie_tol=0.25):
    labels = []
    for x_value, y_value in zip(g_x, g_y):
        if abs(float(x_value) - float(y_value)) <= float(tie_tol):
            labels.append("both")
        elif x_value > y_value:
            labels.append("state")
        else:
            labels.append("performance")
    return np.asarray(labels, dtype=object)


def cusum_path(scores, k_ref):
    path = np.zeros(len(scores), dtype=float)
    current = 0.0
    for i, score in enumerate(scores):
        current = max(0.0, current + float(score) - float(k_ref))
        path[i] = current
    return path


def first_alarm(path, threshold):
    hits = np.where(path >= threshold)[0]
    if len(hits) == 0:
        return None
    return int(hits[0])


def calibrate_threshold(train_scores, k_ref=0.5, target_quantile=0.99,
                        bootstrap_runs=200, run_length=None, seed=1):
    """Bootstrap Phase I score sequences to choose a simple CUSUM threshold."""
    rng = np.random.RandomState(seed)
    values = np.asarray(train_scores, dtype=float)
    if run_length is None:
        run_length = len(values)
    maxima = np.zeros(int(bootstrap_runs), dtype=float)
    for b in range(int(bootstrap_runs)):
        sample = values[rng.randint(0, len(values), size=int(run_length))]
        maxima[b] = cusum_path(sample, k_ref).max()
    threshold = float(np.quantile(maxima, float(target_quantile)))
    return max(threshold, 1e-6)
