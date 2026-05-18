# GLTR State-Performance Monitoring Prototype

This repository contains a research prototype for graph-local monitoring of
repeated multi-agent systems.

The core idea is:

```text
Fit an in-control directed graph/phase predictor
-> compute agent-phase surprise scores
-> scan graph-local regions with Top-R aggregation
-> compute final-outcome surprise
-> combine state and performance evidence
-> run CUSUM across episodes
-> report alarm time, suspicious graph region, and suspicious agent-phase pairs
```

The code is intended for research experiments, not production deployment.

## Included Experiments

### 1. Structural Equation DGP

`src/sem_dgp.py` implements a clean 8-node graph-constrained structural equation
data-generating process.

This experiment is useful for mechanism validation:

- local single-node shifts;
- connected-subgraph shifts;
- edge-propagation shifts;
- phase-shape shifts;
- final performance-mapping shifts;
- global shocks.

### 2. Semi-Structural Supply Chain

`src/data_supply_chain.py` implements an 8-node synthetic supply-chain
generator:

```text
latent operational stress
-> backlog / delay / fill rate / inventory imbalance / order volatility
-> observed intermediate degradation score
-> final cost
```

This experiment is more application-inspired than the pure SEM generator while
remaining controlled enough for detection and localization evaluation.

## Repository Layout

```text
configs/      Small local experiment configs
scripts/      Runnable experiment and summary scripts
src/          Simulation, model fitting, GLTR scoring, CUSUM, metrics
requirements.txt
```

Generated outputs are intentionally ignored by git.

## Setup

Create and activate a Python environment, then install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run Smoke Experiments

Structural equation DGP:

```bash
python scripts/run_sem_dgp.py \
  --config configs/sem_dgp_smoke.yaml \
  --output-dir outputs/sem_dgp/smoke
```

Semi-structural supply chain:

```bash
python scripts/run_supply_chain.py \
  --config configs/supply_chain_smoke.yaml \
  --output-dir outputs/supply_chain/smoke
```

Each run writes:

- `metrics.csv`: method-level detection, delay, localization, and evidence fields;
- `summary.json`: metadata, candidate regions, diagnostics, suspicious region and pairs;
- `run_arrays.npz`: generated arrays and scores for debugging;
- `cusum_curves.png`: representative CUSUM curves.

## Summarize Runs

If you have multiple run folders under `outputs/`, aggregate them with:

```bash
python scripts/summarize_metrics.py \
  --roots outputs/sem_dgp outputs/supply_chain \
  --output-dir outputs/summary
```

## Current Method Variants

The main scoring variants are implemented in `src/gltr_monitor.py`:

- `GLTR_joint_max`: max of graph-local state evidence and final-outcome evidence;
- `GLTR_state_only`: graph-local Top-R state/profile score only;
- `outcome_only`: final outcome surprise only;
- `global_profile`: sum of all agent-phase surprises;
- `topR_no_graph`: Top-R over the full profile without graph-local scanning;
- `graph_local_full_sum`: graph-local scan with full regional sums;
- `GLTR_sum` and `GLTR_weighted`: optional fusion variants.

## Toward an LLM Case Study

The expected LLM case-study interface is:

```text
episodes:
  r[n, s, i]  observed intermediate score for agent i at phase s
  y[n]        final reward/cost/success score
graph:
  directed edges among agents/modules
metadata:
  phases, agent names, perturbation labels if available
```

The current code assumes full observation over all agent-phase pairs. For LLM
workflows where only one or a few agents are active in each phase, this can be
extended with an observation mask.

Good first LLM candidates are controlled workflows with:

- stable directed graph;
- stable phase definitions;
- scalar intermediate scores per active module;
- final correctness/reward/cost;
- controlled perturbations.

A controlled RAG/QA multi-agent workflow is a strong candidate:

```text
Planner -> Retriever -> Reader -> Verifier
```

with phases:

```text
planning, retrieval, generation, verification
```

and perturbations such as retriever degradation, weak planning, verifier
unreliability, or latency/cost degradation.
