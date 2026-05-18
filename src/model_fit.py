"""Simple Phase I model fitting for graph/profile residual scores."""

import numpy as np

from .utils_graph import incoming_neighbors


def _ridge_fit(x, y, ridge):
    penalty = ridge * np.eye(x.shape[1])
    penalty[0, 0] = 0.0
    return np.linalg.solve(x.T.dot(x) + penalty, x.T.dot(y))


def fit_in_control_model(r, y, nodes, directed_edges, ridge=1e-3):
    """Fit a graph-constrained phase regression and final-cost regression."""
    n, s_count, k = r.shape
    incoming = incoming_neighbors(nodes, directed_edges)

    phase0_mean = r[:, 0, :].mean(axis=0)
    phase_models = []
    residuals = np.zeros_like(r)
    residuals[:, 0, :] = r[:, 0, :] - phase0_mean[None, :]

    for s_idx in range(1, s_count):
        models_for_phase = []
        prev = r[:, s_idx - 1, :]
        for i in range(k):
            predictors = sorted(set([i]) | set(incoming[i]))
            x = np.column_stack([np.ones(n), prev[:, predictors]])
            coef = _ridge_fit(x, r[:, s_idx, i], ridge)
            pred = x.dot(coef)
            residuals[:, s_idx, i] = r[:, s_idx, i] - pred
            models_for_phase.append({"target": i, "predictors": predictors, "coef": coef})
        phase_models.append(models_for_phase)

    resid_var = residuals.var(axis=0, ddof=1)
    resid_var = np.maximum(resid_var, 1e-6)

    mean_r = r.mean(axis=1)
    x_y = np.column_stack([np.ones(n), mean_r])
    y_coef = _ridge_fit(x_y, y, ridge)
    y_resid = y - x_y.dot(y_coef)
    y_var = max(float(y_resid.var(ddof=1)), 1e-6)

    return {
        "nodes": list(nodes),
        "directed_edges": [tuple(edge) for edge in directed_edges],
        "phase0_mean": phase0_mean,
        "phase_models": phase_models,
        "resid_var": resid_var,
        "y_coef": y_coef,
        "y_var": y_var,
    }


def predict_r(model, r):
    n, s_count, k = r.shape
    pred = np.zeros_like(r)
    pred[:, 0, :] = model["phase0_mean"][None, :]

    for s_idx in range(1, s_count):
        prev = r[:, s_idx - 1, :]
        for item in model["phase_models"][s_idx - 1]:
            i = item["target"]
            predictors = item["predictors"]
            x = np.column_stack([np.ones(n), prev[:, predictors]])
            pred[:, s_idx, i] = x.dot(item["coef"])
    return pred


def score_intermediate_surprise(model, r):
    pred = predict_r(model, r)
    residual = r - pred
    return (residual ** 2) / model["resid_var"][None, :, :]


def score_final_surprise(model, r, y):
    mean_r = r.mean(axis=1)
    x_y = np.column_stack([np.ones(r.shape[0]), mean_r])
    pred = x_y.dot(model["y_coef"])
    residual = y - pred
    return (residual ** 2) / model["y_var"]
