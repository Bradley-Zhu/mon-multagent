"""Structural equation DGP for mechanism-validation experiments."""

import numpy as np


DEFAULT_NODES = ["A1", "A2", "A3", "A4", "A5", "A6", "A7", "A8"]
DEFAULT_EDGES = [
    ("A1", "A3"),
    ("A2", "A3"),
    ("A2", "A4"),
    ("A3", "A5"),
    ("A4", "A5"),
    ("A3", "A6"),
    ("A5", "A7"),
    ("A6", "A7"),
    ("A5", "A8"),
    ("A7", "A8"),
]
DEFAULT_PHASES = ["early", "middle", "late"]


def _edge_matrix(nodes, edges, value):
    index = {name: idx for idx, name in enumerate(nodes)}
    matrix = np.zeros((len(nodes), len(nodes)), dtype=float)
    for parent, child in edges:
        matrix[index[child], index[parent]] = float(value)
    return matrix


def default_parameters(config):
    nodes = config.get("nodes", DEFAULT_NODES)
    edges = [tuple(edge) for edge in config.get("edges", DEFAULT_EDGES)]
    phases = config.get("phases", DEFAULT_PHASES)
    k = len(nodes)
    beta = np.asarray(config.get("final_cost_beta", np.linspace(0.5, 1.2, k)), dtype=float)
    if len(beta) != k:
        raise ValueError("final_cost_beta length must match number of nodes")

    a_value = float(config.get("a_value", 0.35))
    b_value = float(config.get("b_value", 0.22))
    transition = np.diag(np.repeat(a_value, k)) + _edge_matrix(nodes, edges, b_value)
    spectral_radius = max(abs(np.linalg.eigvals(transition)))
    if spectral_radius >= 1.0:
        raise ValueError("SEM transition is unstable; reduce a_value or b_value")

    return {
        "nodes": nodes,
        "edges": edges,
        "phases": phases,
        "a_matrix": np.diag(np.repeat(a_value, k)),
        "b_matrix": _edge_matrix(nodes, edges, b_value),
        "sigma_h": float(config.get("sigma_h", 0.20)),
        "sigma_r": float(config.get("sigma_r", 0.30)),
        "sigma_y": float(config.get("sigma_y", 0.35)),
        "final_cost_alpha": float(config.get("final_cost_alpha", 0.0)),
        "final_cost_beta": beta,
    }


def scenario_metadata(config):
    scenario = config.get("scenario", "se_single_node")
    if scenario == "se_single_node":
        return {"affected_region": ["A5"], "affected_pairs": [["A5", "middle"]]}
    if scenario == "se_connected_subgraph":
        return {
            "affected_region": ["A3", "A5", "A7"],
            "affected_pairs": [[node, phase] for node in ["A3", "A5", "A7"]
                               for phase in DEFAULT_PHASES],
        }
    if scenario == "se_edge_propagation":
        return {"affected_region": ["A5", "A7"], "affected_pairs": []}
    if scenario == "se_phase_shape":
        return {
            "affected_region": DEFAULT_NODES,
            "affected_pairs": [[node, "late"] for node in DEFAULT_NODES],
        }
    if scenario == "se_performance_mapping":
        return {"affected_region": DEFAULT_NODES, "affected_pairs": []}
    if scenario == "se_global_shock":
        return {
            "affected_region": DEFAULT_NODES,
            "affected_pairs": [[node, phase] for node in DEFAULT_NODES
                               for phase in DEFAULT_PHASES],
        }
    return {"affected_region": [], "affected_pairs": []}


def simulate_episodes(n_episodes, params, rng, scenario="in_control", tau=None,
                      shift_magnitude=1.0):
    nodes = params["nodes"]
    phases = params["phases"]
    k = len(nodes)
    s_count = len(phases)
    idx = {name: i for i, name in enumerate(nodes)}
    phase_idx = {name: i for i, name in enumerate(phases)}

    h = np.zeros((n_episodes, s_count, k), dtype=float)
    r = np.zeros_like(h)
    y = np.zeros(n_episodes, dtype=float)
    base_transition = params["a_matrix"] + params["b_matrix"]

    for n in range(n_episodes):
        changed = tau is not None and n >= tau
        transition = base_transition.copy()
        beta = params["final_cost_beta"].copy()
        cost_offset = 0.0

        if changed and scenario == "se_edge_propagation":
            transition[idx["A7"], idx["A5"]] += 0.18 * shift_magnitude
        if changed and scenario == "se_performance_mapping":
            beta = beta + 0.35 * shift_magnitude
            cost_offset = 0.25 * shift_magnitude

        h[n, 0, :] = rng.normal(0.0, params["sigma_h"], size=k)
        for s_idx in range(1, s_count):
            h[n, s_idx, :] = (
                transition.dot(h[n, s_idx - 1, :])
                + rng.normal(0.0, params["sigma_h"], size=k)
            )

        if changed and scenario == "se_single_node":
            h[n, phase_idx["middle"], idx["A5"]] += shift_magnitude
        elif changed and scenario == "se_connected_subgraph":
            for node in ["A3", "A5", "A7"]:
                h[n, :, idx[node]] += shift_magnitude
        elif changed and scenario == "se_phase_shape":
            h[n, phase_idx["late"], :] += shift_magnitude
        elif changed and scenario == "se_global_shock":
            h[n, :, :] += shift_magnitude

        r[n, :, :] = h[n, :, :] + rng.normal(0.0, params["sigma_r"], size=(s_count, k))
        mean_h = h[n, :, :].mean(axis=0)
        y[n] = (
            params["final_cost_alpha"]
            + beta.dot(mean_h)
            + cost_offset
            + rng.normal(0.0, params["sigma_y"])
        )

    return {"h": h, "r": r, "y": y}


def make_sem_dataset(config):
    seed = int(config.get("seed", 1))
    rng = np.random.RandomState(seed)
    params = default_parameters(config)
    n0 = int(config.get("n0", 500))
    n1 = int(config.get("n1", 300))
    tau = int(config.get("tau", 100))
    scenario = config.get("scenario", "se_single_node")
    shift_magnitude = float(config.get("shift_magnitude", 1.0))

    phase1 = simulate_episodes(n0, params, rng, scenario="in_control")
    phase2 = simulate_episodes(
        n1, params, rng, scenario=scenario, tau=tau,
        shift_magnitude=shift_magnitude
    )
    metadata = {
        "experiment": "sem_dgp",
        "nodes": params["nodes"],
        "edges": params["edges"],
        "phases": params["phases"],
        "scenario": scenario,
        "seed": seed,
        "n0": n0,
        "n1": n1,
        "tau": tau,
        "shift_magnitude": shift_magnitude,
    }
    metadata.update(scenario_metadata(config))
    return {"phase1": phase1, "phase2": phase2, "metadata": metadata}
