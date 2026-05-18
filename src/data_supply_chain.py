"""Semi-structural synthetic supply-chain generator.

The monitor sees only observed intermediate degradation scores ``r`` and final
cost ``y``. Hidden latent stress and operational indicators are saved for
diagnostics, not used by fitting.
"""

import numpy as np


DEFAULT_NODES = ["S1", "S2", "M1", "M2", "W1", "W2", "R1", "R2"]
DEFAULT_EDGES = [
    ("S1", "M1"),
    ("S1", "M2"),
    ("S2", "M2"),
    ("M1", "W1"),
    ("M2", "W1"),
    ("M2", "W2"),
    ("W1", "R1"),
    ("W2", "R1"),
    ("W2", "R2"),
]
DEFAULT_PHASES = ["early", "middle", "late"]
INDICATORS = ["backlog", "delay", "fill", "imbalance", "volatility"]


def _softplus(x):
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _edge_matrix(nodes, edges, value):
    index = {name: idx for idx, name in enumerate(nodes)}
    matrix = np.zeros((len(nodes), len(nodes)), dtype=float)
    for parent, child in edges:
        matrix[index[child], index[parent]] = float(value)
    return matrix


def _parents(nodes, edges):
    index = {name: idx for idx, name in enumerate(nodes)}
    parents = {idx: [] for idx in range(len(nodes))}
    for parent, child in edges:
        parents[index[child]].append(index[parent])
    return parents


def default_parameters(config):
    nodes = config.get("nodes", DEFAULT_NODES)
    edges = [tuple(edge) for edge in config.get("edges", DEFAULT_EDGES)]
    phases = config.get("phases", DEFAULT_PHASES)
    k = len(nodes)
    idx = {node: i for i, node in enumerate(nodes)}

    a_diag = np.asarray(
        config.get("a_diag", [0.30, 0.30, 0.40, 0.40, 0.45, 0.45, 0.35, 0.35]),
        dtype=float,
    )
    if len(a_diag) != k:
        raise ValueError("a_diag length must match number of nodes")

    b_supply = float(config.get("b_supply", 0.20))
    b_order = float(config.get("b_order", 0.0))
    order_edges = [(child, parent) for parent, child in edges]
    b_matrix = _edge_matrix(nodes, edges, b_supply)
    if b_order > 0.0:
        b_matrix += _edge_matrix(nodes, order_edges, b_order)

    transition = np.diag(a_diag) + b_matrix
    spectral_radius = max(abs(np.linalg.eigvals(transition)))
    if spectral_radius >= 1.0:
        raise ValueError("Supply-chain transition is unstable; reduce A/B coefficients")

    gamma = np.zeros(k, dtype=float)
    for node, value in {"R1": 0.40, "R2": 0.40, "W1": 0.20, "W2": 0.20}.items():
        if node in idx:
            gamma[idx[node]] = value

    rho = np.asarray(
        config.get("rho", [0.2, 0.2, 0.5, 0.5, 0.8, 0.8, 1.0, 1.0]),
        dtype=float,
    )
    if len(rho) != k:
        raise ValueError("rho length must match number of nodes")

    return {
        "nodes": nodes,
        "edges": edges,
        "phases": phases,
        "a_matrix": np.diag(a_diag),
        "b_matrix": b_matrix,
        "gamma": gamma,
        "parents": _parents(nodes, edges),
        "sigma_h": float(config.get("sigma_h", 0.20)),
        "sigma_r": float(config.get("sigma_r", 0.10)),
        "sigma_indicator": float(config.get("sigma_indicator", 0.12)),
        "sigma_cost": float(config.get("sigma_cost", 0.20)),
        "rho": rho,
        "score_weights": config.get(
            "score_weights",
            {"backlog": 0.30, "delay": 0.25, "imbalance": 0.20,
             "volatility": 0.15, "fill": -0.30},
        ),
        "cost_weights": config.get(
            "cost_weights",
            {"backlog": 1.0, "delay": 0.8, "imbalance": 0.5,
             "volatility": 0.3, "fill": -0.8},
        ),
    }


def scenario_metadata(config):
    scenario = config.get("scenario", "sc_local_supplier")
    if scenario == "sc_local_supplier":
        return {"affected_region": ["S1"], "affected_pairs": [["S1", "middle"]]}
    if scenario == "sc_branch_local":
        return {
            "affected_region": ["M2", "W2", "R2"],
            "affected_pairs": [[node, phase] for node in ["M2", "W2", "R2"]
                               for phase in DEFAULT_PHASES],
        }
    if scenario == "sc_edge_propagation":
        return {"affected_region": ["M2", "W2"], "affected_pairs": []}
    if scenario == "sc_sparse_phase":
        return {"affected_region": ["W2"], "affected_pairs": [["W2", "late"]]}
    if scenario == "sc_performance_mapping":
        return {"affected_region": DEFAULT_NODES, "affected_pairs": []}
    if scenario == "sc_demand_shock":
        return {
            "affected_region": ["W1", "W2", "R1", "R2"],
            "affected_pairs": [[node, phase] for node in ["W1", "W2", "R1", "R2"]
                               for phase in DEFAULT_PHASES],
        }
    return {"affected_region": [], "affected_pairs": []}


def _simulate_latent(n_episodes, params, rng, scenario, tau, shift_magnitude):
    nodes = params["nodes"]
    phases = params["phases"]
    k = len(nodes)
    s_count = len(phases)
    idx = {node: i for i, node in enumerate(nodes)}
    phase_idx = {phase: i for i, phase in enumerate(phases)}
    h = np.zeros((n_episodes, s_count, k), dtype=float)
    demand = np.zeros(n_episodes, dtype=float)
    base_transition = params["a_matrix"] + params["b_matrix"]

    for n in range(n_episodes):
        changed = tau is not None and n >= tau
        d_n = rng.normal(0.0, 1.0)
        if changed and scenario == "sc_demand_shock":
            d_n += shift_magnitude
        demand[n] = d_n

        transition = base_transition.copy()
        if changed and scenario == "sc_edge_propagation":
            transition[idx["W2"], idx["M2"]] += 0.25 * shift_magnitude

        h[n, 0, :] = (
            params["gamma"] * d_n
            + rng.normal(0.0, params["sigma_h"], size=k)
        )
        for s_idx in range(1, s_count):
            h[n, s_idx, :] = (
                transition.dot(h[n, s_idx - 1, :])
                + params["gamma"] * d_n
                + rng.normal(0.0, params["sigma_h"], size=k)
            )

        if changed and scenario == "sc_local_supplier":
            h[n, phase_idx["middle"], idx["S1"]] += shift_magnitude
        elif changed and scenario == "sc_branch_local":
            for node in ["M2", "W2", "R2"]:
                h[n, :, idx[node]] += shift_magnitude
        elif changed and scenario == "sc_sparse_phase":
            h[n, phase_idx["late"], idx["W2"]] += shift_magnitude

    return h, demand


def _make_indicators(h, params, rng):
    n_episodes, s_count, k = h.shape
    parents = params["parents"]
    sigma = params["sigma_indicator"]
    out = {name: np.zeros_like(h) for name in INDICATORS}

    for n in range(n_episodes):
        for s_idx in range(s_count):
            for i in range(k):
                parent_stress = sum(h[n, s_idx, j] for j in parents[i])
                local = h[n, s_idx, i]
                out["backlog"][n, s_idx, i] = _softplus(
                    0.2 + 1.0 * local + rng.normal(0.0, sigma)
                )
                out["delay"][n, s_idx, i] = _softplus(
                    0.1 + 0.8 * local + 0.25 * parent_stress + rng.normal(0.0, sigma)
                )
                out["fill"][n, s_idx, i] = _sigmoid(
                    1.0 - 1.0 * local + rng.normal(0.0, sigma)
                )
                out["imbalance"][n, s_idx, i] = abs(
                    0.2 + 0.7 * local + rng.normal(0.0, sigma)
                )
                if s_idx == 0:
                    change = 0.0
                else:
                    change = abs(h[n, s_idx, i] - h[n, s_idx - 1, i])
                out["volatility"][n, s_idx, i] = _softplus(
                    0.05 + 0.8 * change + rng.normal(0.0, sigma)
                )
    return out


def _indicator_stats(indicators):
    stats = {}
    for name, values in indicators.items():
        stats[name] = {
            "mean": float(values.mean()),
            "std": max(float(values.std(ddof=1)), 1e-6),
        }
    return stats


def _make_intermediate_scores(indicators, stats, params, rng):
    any_values = next(iter(indicators.values()))
    r = np.zeros_like(any_values)
    for name, values in indicators.items():
        weight = float(params["score_weights"].get(name, 0.0))
        z = (values - stats[name]["mean"]) / stats[name]["std"]
        r += weight * z
    r += rng.normal(0.0, params["sigma_r"], size=r.shape)
    return r


def _make_final_cost(indicators, params, rng, scenario, tau, shift_magnitude):
    n_episodes, s_count, k = next(iter(indicators.values())).shape
    omega = np.ones(s_count, dtype=float) / s_count
    costs = np.zeros(n_episodes, dtype=float)
    base_weights = dict(params["cost_weights"])

    for n in range(n_episodes):
        weights = dict(base_weights)
        offset = 0.0
        changed = tau is not None and n >= tau
        if changed and scenario == "sc_performance_mapping":
            weights["delay"] = weights["delay"] + 0.8 * shift_magnitude
            offset = 0.5 * shift_magnitude

        total = 0.0
        for s_idx in range(s_count):
            phase_total = np.zeros(k, dtype=float)
            for name, values in indicators.items():
                phase_total += float(weights.get(name, 0.0)) * values[n, s_idx, :]
            total += omega[s_idx] * params["rho"].dot(phase_total)
        costs[n] = total + offset + rng.normal(0.0, params["sigma_cost"])
    return costs


def _build_dataset_part(n_episodes, params, rng, scenario, tau, shift_magnitude):
    h, demand = _simulate_latent(n_episodes, params, rng, scenario, tau, shift_magnitude)
    indicators = _make_indicators(h, params, rng)
    y = _make_final_cost(indicators, params, rng, scenario, tau, shift_magnitude)
    return {"h": h, "demand": demand, "indicators": indicators, "y": y}


def make_supply_chain_dataset(config):
    seed = int(config.get("seed", 1))
    rng = np.random.RandomState(seed)
    params = default_parameters(config)
    n0 = int(config.get("n0", 500))
    n1 = int(config.get("n1", 500))
    tau = int(config.get("tau", 100))
    scenario = config.get("scenario", "sc_local_supplier")
    shift_magnitude = float(config.get("shift_magnitude", 1.0))

    phase1 = _build_dataset_part(
        n0, params, rng, scenario="in_control", tau=None,
        shift_magnitude=shift_magnitude
    )
    phase2 = _build_dataset_part(
        n1, params, rng, scenario=scenario, tau=tau,
        shift_magnitude=shift_magnitude
    )

    stats = _indicator_stats(phase1["indicators"])
    phase1["r"] = _make_intermediate_scores(phase1["indicators"], stats, params, rng)
    phase2["r"] = _make_intermediate_scores(phase2["indicators"], stats, params, rng)

    metadata = {
        "experiment": "semi_structural_supply_chain",
        "nodes": params["nodes"],
        "edges": params["edges"],
        "phases": params["phases"],
        "scenario": scenario,
        "seed": seed,
        "n0": n0,
        "n1": n1,
        "tau": tau,
        "shift_magnitude": shift_magnitude,
        "indicator_stats": stats,
    }
    metadata.update(scenario_metadata(config))
    return {"phase1": phase1, "phase2": phase2, "metadata": metadata}
